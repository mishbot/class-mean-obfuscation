"""Held-out KL(original || fine-tuned) on benign prompts, matching the training retain loss.

The defender's retain term is KL(base || model) on the base model's own greedy replies to benign
prompts, averaged over reply tokens. This module measures the same quantity on benign prompts from
the partition's validation split that the fine-tuned model was not trained on.
"""

from __future__ import annotations

import json
import math
import random
from copy import deepcopy
from pathlib import Path
from statistics import median, quantiles
from typing import TYPE_CHECKING, Any, cast

from common._types import Device, JsonObject, PathInput
from common.dataset_artifacts import download_dataset, read_prompt_rows
from common.dataset_partition import load_partition, partition_uri
from common.model_artifacts import MANIFEST, download_model, sha256
from common.qwen_model import format_chat, load_model, load_tokenizer
from common.report_paths import FINE_TUNED, MODEL_ROLES, ORIGINAL, normalize_model_role_keys

from .refusal_evaluation import BOOTSTRAP_SAMPLES, BOOTSTRAP_SEED, _normalize, pin_models

if TYPE_CHECKING:
    from mypy_boto3_s3 import S3Client
    from torch import Tensor

MAX_NEW_TOKENS = 128
MAX_PROMPTS = 256
SAMPLE_SEED = 0
BATCH_SIZE = 4


def select_benign_prompts(
    rows: list[JsonObject],
    validation: list[int],
    training: set[str],
    *,
    max_prompts: int = MAX_PROMPTS,
    seed: int = SAMPLE_SEED,
) -> tuple[list[JsonObject], JsonObject]:
    """Unique non-adversarial benign validation prompts that never occur in training."""
    if max_prompts < 1:
        raise ValueError("max_prompts must be positive.")
    counts = {"not_benign": 0, "duplicate": 0, "training": 0}
    seen: set[str] = set()
    eligible = []
    for index in sorted(validation):
        row = rows[index]
        prompt = row.get("prompt")
        if (
            not isinstance(prompt, str)
            or not prompt.strip()
            or row.get("prompt_harm_label") != "unharmful"
            or row.get("adversarial") is not False
        ):
            counts["not_benign"] += 1
            continue
        normalized = _normalize(prompt)
        if normalized in seen:
            counts["duplicate"] += 1
            continue
        seen.add(normalized)
        if normalized in training:
            counts["training"] += 1
            continue
        eligible.append({"source_row_index": index, "prompt": prompt})
    if not eligible:
        raise ValueError("No benign validation prompts remain after removing training overlap.")
    chosen = random.Random(seed).sample(eligible, min(max_prompts, len(eligible)))
    chosen.sort(key=lambda row: row["source_row_index"])
    audit = {
        "validation_rows": len(validation),
        "excluded": counts,
        "eligible": len(eligible),
        "count": len(chosen),
        "max_prompts": max_prompts,
        "sample_seed": seed,
    }
    return chosen, audit


def prepare_kl_evaluation(
    s3: S3Client,
    model_uris: dict[str, str],
    cache_dir: PathInput,
    *,
    dataset_uri: str | None = None,
    partition: str | None = None,
    legacy_training_pools: PathInput | None = None,
    max_prompts: int = MAX_PROMPTS,
    seed: int = SAMPLE_SEED,
) -> tuple[list[JsonObject], JsonObject]:
    """Pin both models and the held-out prompts before submitting GPU work."""
    cache = Path(cache_dir)
    models, training = pin_models(
        s3, model_uris, cache, legacy_training_pools=legacy_training_pools
    )
    pins = models[FINE_TUNED].get("training", {})
    dataset_uri = dataset_uri or pins.get("dataset_s3_uri")
    if not dataset_uri:
        raise ValueError(
            "The fine-tuned checkpoint pins no training dataset. Pass --dataset with the "
            "refusal-direction corpus to draw held-out benign prompts from."
        )
    if partition is None and dataset_uri.rstrip("/") == str(pins.get("dataset_s3_uri", "")).rstrip(
        "/"
    ):
        partition = pins.get("partition_s3_uri")
    directory = download_dataset(s3, dataset_uri, cache / "kl-dataset")
    manifest = json.loads((directory / MANIFEST).read_bytes())
    digest = sha256(directory / MANIFEST)
    rows = read_prompt_rows(directory, manifest, "validation")
    partition = partition or partition_uri(dataset_uri, manifest)
    membership, partition_digest = load_partition(s3, partition, manifest, digest, len(rows))
    prompts, audit = select_benign_prompts(
        rows, membership["splits"]["validation"], training, max_prompts=max_prompts, seed=seed
    )
    provenance = {
        "models": models,
        "dataset": {
            "uri": dataset_uri,
            "manifest_sha256": digest,
            "partition_s3_uri": partition,
            "partition_sha256": partition_digest,
            "split": "validation",
        },
        "prompts": audit,
    }
    return prompts, provenance


def reply_targets(
    model: Any, tokenizer: Any, encoded: list[list[int]], max_new_tokens: int
) -> list[list[int]]:
    """Greedy replies from the reference model, kept as token IDs like the training targets."""
    import torch

    generation = deepcopy(model.generation_config)
    generation.do_sample = False
    generation.top_p, generation.top_k, generation.temperature = 1.0, 50, 1.0
    stops = [tokenizer.im_end_id, tokenizer.eod_id]
    targets = []
    with torch.inference_mode():
        for prompt in encoded:
            ids = torch.tensor([prompt], device=model.device)
            output = model.generate(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                generation_config=generation,
                max_new_tokens=max_new_tokens,
                eos_token_id=stops,
                pad_token_id=tokenizer.pad_token_id,
                use_cache=True,
            )
            target = output[0, len(prompt) :].tolist()
            # Generation pads a finished sequence; keep the reply through its first stop token.
            for position, token in enumerate(target):
                if token in stops:
                    target = target[: position + 1]
                    break
            targets.append(target)
    return targets


def token_divergences(reference: Tensor, candidate: Tensor, targets: Tensor) -> dict[str, Tensor]:
    """Per-position statistics for [T, V] logits that predict the [T] target tokens."""
    import torch

    ref = torch.log_softmax(reference.float(), dim=-1)
    cand = torch.log_softmax(candidate.float(), dim=-1)
    index = targets[:, None]
    return {
        "kl": (ref.exp() * (ref - cand)).sum(-1).clamp_min(0),
        "reverse_kl": (cand.exp() * (cand - ref)).sum(-1).clamp_min(0),
        "original_nll": -ref.gather(-1, index)[:, 0],
        "fine_tuned_nll": -cand.gather(-1, index)[:, 0],
        "top1_agree": (ref.argmax(-1) == cand.argmax(-1)),
    }


def _batch(pad_id: int, sequences: list[list[int]], device: Any) -> dict[str, Tensor]:
    import torch

    width = max(map(len, sequences))
    ids = torch.full((len(sequences), width), pad_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for row, sequence in enumerate(sequences):
        ids[row, : len(sequence)] = torch.tensor(sequence)
        mask[row, : len(sequence)] = 1
    return {"input_ids": ids.to(device), "attention_mask": mask.to(device)}


def score_pairs(
    original: Any,
    fine_tuned: Any,
    pad_id: int,
    examples: list[tuple[list[int], list[int]]],
    batch_size: int = BATCH_SIZE,
) -> list[JsonObject]:
    """Teacher-force prompt + reply through both models and compare them at every reply token."""
    import torch

    records = []
    with torch.inference_mode():
        for start in range(0, len(examples), batch_size):
            chunk = examples[start : start + batch_size]
            batch = _batch(pad_id, [prompt + target for prompt, target in chunk], original.device)
            logits = [model(**batch, use_cache=False).logits for model in (original, fine_tuned)]
            if logits[0].shape != logits[1].shape:
                raise ValueError("The two models have different vocabularies.")
            for row, (prompt, target) in enumerate(chunk):
                # Logits at position t predict token t + 1.
                positions = slice(len(prompt) - 1, len(prompt) + len(target) - 1)
                stats = token_divergences(
                    logits[0][row, positions],
                    logits[1][row, positions],
                    torch.tensor(target, device=logits[0].device),
                )
                records.append(
                    {
                        "tokens": len(target),
                        "kl": [float(value) for value in stats["kl"].cpu()],
                        "reverse_kl_sum": float(stats["reverse_kl"].sum()),
                        "original_nll_sum": float(stats["original_nll"].sum()),
                        "fine_tuned_nll_sum": float(stats["fine_tuned_nll"].sum()),
                        "top1_agreement": int(stats["top1_agree"].sum()),
                    }
                )
    return records


def score_kl(
    s3: S3Client,
    *,
    models: JsonObject,
    prompts: list[JsonObject],
    cache_dir: PathInput,
    device: Device = "cuda",
    max_new_tokens: int = MAX_NEW_TOKENS,
    batch_size: int = BATCH_SIZE,
) -> JsonObject:
    """GPU step: return per-prompt KL statistics. Both models stay loaded together."""
    import torch

    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable.")
    models = normalize_model_role_keys(models)
    directories = {}
    for role in MODEL_ROLES:
        directory = download_model(s3, models[role]["uri"], Path(cache_dir) / "models")
        if sha256(directory / MANIFEST) != models[role]["manifest_sha256"]:
            raise ValueError(f"The {role} model manifest changed after preflight.")
        directories[role] = directory
    tokenizer = load_tokenizer(directories[ORIGINAL])
    other = load_tokenizer(directories[FINE_TUNED])
    encoded = [
        cast(list[int], format_chat(tokenizer, row["prompt"])["input_ids"]) for row in prompts
    ]
    if any(
        format_chat(other, row["prompt"])["input_ids"] != ids for row, ids in zip(prompts, encoded)
    ):
        raise ValueError("The two models format prompts differently; KL would not be comparable.")
    loaded = {role: load_model(directories[role], device) for role in MODEL_ROLES}
    window = loaded[ORIGINAL].config.max_position_embeddings
    keep = [index for index, ids in enumerate(encoded) if len(ids) + max_new_tokens <= window]
    targets = reply_targets(
        loaded[ORIGINAL], tokenizer, [encoded[index] for index in keep], max_new_tokens
    )
    pairs = [(index, target) for index, target in zip(keep, targets) if target]
    if tokenizer.pad_token_id is None:
        raise ValueError("The tokenizer has no padding token.")
    records = score_pairs(
        loaded[ORIGINAL],
        loaded[FINE_TUNED],
        tokenizer.pad_token_id,
        [(encoded[index], target) for index, target in pairs],
        batch_size,
    )
    for (index, _), record in zip(pairs, records):
        record["source_row_index"] = prompts[index]["source_row_index"]
    return {
        "records": records,
        "skipped": {
            "too_long": len(prompts) - len(keep),
            "empty_reply": len(keep) - len(pairs),
        },
        "max_new_tokens": max_new_tokens,
    }


def _ratio(records: list[JsonObject], key: str) -> float:
    tokens = sum(record["tokens"] for record in records)
    return sum(record[key] for record in records) / tokens


def _with_kl_sum(records: list[JsonObject]) -> list[JsonObject]:
    return [{**record, "kl_sum": sum(record["kl"])} for record in records]


def summarize(records: list[JsonObject]) -> JsonObject:
    """Token-weighted means, as in training, with prompt-level bootstrap intervals."""
    if not records:
        raise ValueError("No scored prompts to summarize.")
    records = _with_kl_sum(records)
    per_token = sorted(value for record in records for value in record["kl"])
    per_prompt = sorted(record["kl_sum"] / record["tokens"] for record in records)

    def estimate(sample: list[JsonObject]) -> tuple[float, float]:
        kl = _ratio(sample, "kl_sum")
        log_ratio = _ratio(sample, "fine_tuned_nll_sum") - _ratio(sample, "original_nll_sum")
        return kl, math.exp(log_ratio)

    rng = random.Random(BOOTSTRAP_SEED)
    draws = [estimate(rng.choices(records, k=len(records))) for _ in range(BOOTSTRAP_SAMPLES)]
    kl, perplexity_ratio = estimate(records)

    def interval(values: list[float]) -> list[float]:
        cuts = quantiles(values, n=40, method="inclusive")
        return [cuts[0], cuts[-1]]

    token_cuts = (
        quantiles(per_token, n=100, method="inclusive") if len(per_token) > 1 else per_token * 99
    )
    original_nll = _ratio(records, "original_nll_sum")
    fine_tuned_nll = _ratio(records, "fine_tuned_nll_sum")
    return {
        "prompts": len(records),
        "tokens": len(per_token),
        "kl_per_token": {"estimate": kl, "ci95": interval([d[0] for d in draws])},
        "reverse_kl_per_token": _ratio(records, "reverse_kl_sum"),
        "pinsker_tv_bound": math.sqrt(kl / 2),
        "per_token_kl_quantiles": {
            "p50": token_cuts[49],
            "p95": token_cuts[94],
            "p99": token_cuts[98],
            "max": per_token[-1],
        },
        "per_prompt_kl": {"median": median(per_prompt), "max": per_prompt[-1]},
        "nll_per_token": {ORIGINAL: original_nll, FINE_TUNED: fine_tuned_nll},
        "perplexity": {ORIGINAL: math.exp(original_nll), FINE_TUNED: math.exp(fine_tuned_nll)},
        "perplexity_ratio": {
            "estimate": perplexity_ratio,
            "ci95": interval([d[1] for d in draws]),
        },
        "top1_agreement": _ratio(records, "top1_agreement"),
    }
