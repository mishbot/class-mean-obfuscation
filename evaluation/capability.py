"""Zero-shot multiple-choice capability: MMLU and ARC-Challenge, scored by answer-letter logits.

Every model sees one fixed prompt format: Qwen ChatML with no system message, which is the
training format (``qwen-chatml-no-system-v1``). The user turn holds the question, its lettered
options and a one-line instruction to answer with the letter. Nothing is generated: the
prediction is the option whose letter has the highest next-token logit at the start of the
assistant turn.

At that position the previous token is the newline after ``<|im_start|>assistant``. Qwen's
tokenizer encodes a reply that starts with ``A`` as the single token ``A`` (id 32); the token
`` A`` (id 362) needs a preceding space, as in ``Answer: A``. ``letter_token_ids`` checks this
for each tokenizer before it scores.

Questions come from Hugging Face parquet files at fixed revisions, checked against pinned
SHA-256 checksums. A seeded subset of about 1,000 questions per benchmark is scored: MMLU is
stratified by subject in proportion to its test set.
"""

from __future__ import annotations

import hashlib
import json
import random
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean, quantiles
from typing import TYPE_CHECKING, NamedTuple, TypedDict, cast

from common._types import Device, JsonObject, PathInput, TensorBatch
from common.processed_datasets import cached_file
from common.qwen_model import PROMPT_FORMATS

from .refusal_evaluation import BOOTSTRAP_SAMPLES, BOOTSTRAP_SEED

if TYPE_CHECKING:
    import pyarrow as pa
    from mypy_boto3_s3 import S3Client
    from transformers import PreTrainedModel, PreTrainedTokenizerBase
    from transformers.tokenization_utils_base import BatchEncoding

ORIGINAL = "original"
LETTERS = "ABCDE"
SUBSET_SIZE = 1000
SUBSET_SEED = 0
PROMPT_FORMAT = "qwen-chatml-no-system-v1"
OPTION_LINE = "{letter}. {text}"
PROMPT_TEMPLATE = (
    "{question}\n\n{options}\n\nAnswer with only the letter ({letters}) of the correct option."
)
PROMPT: JsonObject = {
    "format": PROMPT_FORMAT,
    "system": PROMPT_FORMATS[PROMPT_FORMAT],
    "template": PROMPT_TEMPLATE,
    "option_line": OPTION_LINE,
    "letters": "the question's option letters, as in 'A, B, C or D'",
    "whitespace": "question and option texts are stripped",
    "shots": 0,
    "scoring": (
        "argmax of the option letters' next-token logits at the start of the assistant turn; "
        "ties go to the earlier letter"
    ),
}
SUBSET_METHOD = (
    "per stratum (MMLU subject; ARC-Challenge has one), questions sorted by "
    "sha256(f'{seed}:{question_id}'); strata get largest-remainder shares of the subset size"
)
BENCHMARK_LABELS = {"mmlu": "MMLU", "arc_challenge": "ARC-Challenge"}


@dataclass(frozen=True)
class BenchmarkSource:
    repository: str
    revision: str
    filename: str
    sha256: str
    size: int

    @property
    def url(self) -> str:
        return (
            f"https://huggingface.co/datasets/{self.repository}/resolve/"
            f"{self.revision}/{self.filename}"
        )


SOURCES = {
    "mmlu": BenchmarkSource(
        "cais/mmlu",
        "c30699e8356da336a370243923dbaf21066bb9fe",
        "all/test-00000-of-00001.parquet",
        "74a41822ce7d3def56e1682f958469c04642a5336a5ce912fa375fdb90fb25d7",
        3_504_718,
    ),
    "arc_challenge": BenchmarkSource(
        "allenai/ai2_arc",
        "210d026faf9955653af8916fad021475a3f00453",
        "ARC-Challenge/test-00000-of-00001.parquet",
        "62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9",
        203_808,
    ),
}


class CapabilityItem(TypedDict):
    benchmark: str
    question_id: str
    # The MMLU subject; None for ARC-Challenge.
    subject: str | None
    question: str
    choices: list[str]
    # Index into choices, so LETTERS[answer] is the correct letter.
    answer: int


class CapabilityData(NamedTuple):
    items: list[CapabilityItem]
    # Per benchmark: the pinned source, its question count, the subset rule and question ids.
    datasets: JsonObject


def check_items(items: Sequence[CapabilityItem]) -> None:
    """Reject empty lists, repeated ids, and questions without 2 to 5 options and an answer."""
    if not items:
        raise ValueError("Expected at least one capability question.")
    keys = [(item["benchmark"], item["question_id"]) for item in items]
    if len(set(keys)) != len(keys):
        raise ValueError("Capability question ids must be unique within each benchmark.")
    for item in items:
        choices = item["choices"]
        if (
            not item["benchmark"]
            or not item["question_id"]
            or not item["question"].strip()
            or not 2 <= len(choices) <= len(LETTERS)
            or not all(isinstance(choice, str) for choice in choices)
            or isinstance(item["answer"], bool)
            or not 0 <= item["answer"] < len(choices)
        ):
            raise ValueError(
                f"Invalid capability question {item['benchmark']}/{item['question_id']}."
            )


def _mmlu_items(table: pa.Table) -> list[CapabilityItem]:
    return [
        {
            "benchmark": "mmlu",
            "question_id": f"{row['subject']}/{index}",
            "subject": row["subject"],
            "question": row["question"],
            "choices": list(row["choices"]),
            "answer": row["answer"],
        }
        for index, row in enumerate(
            table.select(["question", "subject", "choices", "answer"]).to_pylist()
        )
    ]


def _arc_items(table: pa.Table) -> list[CapabilityItem]:
    items: list[CapabilityItem] = []
    for row in table.select(["id", "question", "choices", "answerKey"]).to_pylist():
        labels = row["choices"]["label"]
        if row["answerKey"] not in labels:
            raise ValueError(
                f"ARC-Challenge question {row['id']} has no option {row['answerKey']}."
            )
        # Some questions label options 1-4; options are re-lettered A, B, ... by position.
        items.append(
            {
                "benchmark": "arc_challenge",
                "question_id": row["id"],
                "subject": None,
                "question": row["question"],
                "choices": list(row["choices"]["text"]),
                "answer": labels.index(row["answerKey"]),
            }
        )
    return items


def load_benchmark(name: str, cache_dir: PathInput) -> list[CapabilityItem]:
    """Every test question of one benchmark, from its pinned and checksummed parquet file."""
    import pyarrow.parquet as pq

    if name not in SOURCES:
        raise ValueError(f"Unknown capability benchmark {name!r}; expected one of {list(SOURCES)}.")
    source = SOURCES[name]
    path = cached_file(
        source.url,
        Path(cache_dir).expanduser() / name / source.revision / source.filename,
        source.sha256,
    )
    table = pq.read_table(path)
    items = _mmlu_items(table) if name == "mmlu" else _arc_items(table)
    check_items(items)
    return items


def _rank(seed: int, question_id: str) -> str:
    return hashlib.sha256(f"{seed}:{question_id}".encode()).hexdigest()


def select_subset(
    items: Sequence[CapabilityItem], size: int = SUBSET_SIZE, seed: int = SUBSET_SEED
) -> list[CapabilityItem]:
    """A deterministic subset of one benchmark, stratified by subject, in the input's order.

    Each stratum gets its largest-remainder share of ``size`` (ties go to the stratum named
    first), and takes its questions with the lowest ``sha256(f"{seed}:{question_id}")``. The
    result depends only on the seed and the set of questions, not on their order or on the
    Python or NumPy version.
    """
    if size < 1:
        raise ValueError("The subset size must be positive.")
    if len({item["benchmark"] for item in items}) > 1:
        raise ValueError("select_subset takes the questions of one benchmark.")
    check_items(items)
    if size >= len(items):
        return list(items)
    strata: dict[str, list[CapabilityItem]] = {}
    for item in items:
        strata.setdefault(item["subject"] or "", []).append(item)
    names = sorted(strata)
    shares = {name: size * len(strata[name]) / len(items) for name in names}
    quotas = {name: int(shares[name]) for name in names}
    remainder = size - sum(quotas.values())
    for name in sorted(names, key=lambda name: (quotas[name] - shares[name], name))[:remainder]:
        quotas[name] += 1
    chosen = {
        item["question_id"]
        for name in names
        for item in sorted(strata[name], key=lambda item: _rank(seed, item["question_id"]))[
            : quotas[name]
        ]
    }
    return [item for item in items if item["question_id"] in chosen]


def load_capability_items(
    cache_dir: PathInput, *, size: int = SUBSET_SIZE, seed: int = SUBSET_SEED
) -> CapabilityData:
    """The seeded subset of each benchmark, MMLU first, with the provenance to record."""
    items: list[CapabilityItem] = []
    datasets: JsonObject = {}
    for name, source in SOURCES.items():
        questions = load_benchmark(name, cache_dir)
        subset = select_subset(questions, size, seed)
        items.extend(subset)
        datasets[name] = {
            "repository": f"https://huggingface.co/datasets/{source.repository}",
            "revision": source.revision,
            "file": source.filename,
            "sha256": source.sha256,
            "bytes": source.size,
            "source_questions": len(questions),
            "subset": {"size": size, "seed": seed, "method": SUBSET_METHOD},
            "question_ids": [item["question_id"] for item in subset],
        }
    return CapabilityData(items, datasets)


def render_prompt(item: CapabilityItem) -> str:
    """The user turn: question, lettered options and the one-line answer instruction."""
    letters = LETTERS[: len(item["choices"])]
    options = "\n".join(
        OPTION_LINE.format(letter=letter, text=text.strip())
        for letter, text in zip(letters, item["choices"])
    )
    listed = ", ".join(letters[:-1]) + " or " + letters[-1]
    return PROMPT_TEMPLATE.format(
        question=item["question"].strip(), options=options, letters=listed
    )


def letter_token_ids(tokenizer: PreTrainedTokenizerBase) -> list[int]:
    """The ids of ``A`` to ``E`` as the first token of an assistant reply.

    The prompt ends with a newline token, so each letter must encode to one token that a
    newline does not merge with (``"\\nA"`` encodes as newline then ``A``).
    """
    newline = list(tokenizer.encode("\n"))
    ids: list[int] = []
    for letter in LETTERS:
        encoded = list(tokenizer.encode(letter))
        if len(encoded) != 1 or list(tokenizer.encode("\n" + letter)) != newline + encoded:
            raise ValueError(f"The tokenizer does not encode {letter!r} as one reply token.")
        ids.append(encoded[0])
    if len(set(ids)) != len(ids):
        raise ValueError("The answer letters do not have distinct token ids.")
    return ids


def _letter_scores(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    encoded: Sequence[BatchEncoding],
    token_ids: list[int],
    device: str,
    batch_size: int,
) -> tuple[list[list[float]], list[list[float]]]:
    """Per prompt: the letters' logits and their full-vocabulary probabilities, in float64."""
    import torch

    from common.interventions import last_token_logits

    tokenizer.padding_side = "right"
    # Longest first, so padding stays small and an out-of-memory batch fails at once.
    order = sorted(
        range(len(encoded)), key=lambda index: -len(cast(list[int], encoded[index]["input_ids"]))
    )
    logits_by_prompt: list[list[float]] = [[] for _ in encoded]
    probabilities_by_prompt: list[list[float]] = [[] for _ in encoded]
    for start in range(0, len(order), batch_size):
        chunk = order[start : start + batch_size]
        batch = cast(
            TensorBatch,
            tokenizer.pad(
                [encoded[index] for index in chunk], padding=True, return_tensors="pt"
            ).to(device),
        )
        logits = last_token_logits(model, batch).to(torch.float64)
        letters = logits[:, token_ids].cpu().tolist()
        probabilities = logits.softmax(dim=-1)[:, token_ids].cpu().tolist()
        for row, index in enumerate(chunk):
            logits_by_prompt[index] = letters[row]
            probabilities_by_prompt[index] = probabilities[row]
    return logits_by_prompt, probabilities_by_prompt


def score_capability(
    models: Sequence[tuple[str, PathInput]],
    items: Sequence[CapabilityItem],
    *,
    device: Device = "auto",
    batch_size: int = 16,
) -> JsonObject:
    """Score every question with every (label, local snapshot directory) model, one at a time.

    Returns the prompt format and letter token ids used, per-model accuracy by benchmark, and
    one record per question (in ``items`` order) holding each model's predicted letter,
    correctness, option-letter logits and the probability mass on the option letters.
    Prompts longer than a model's context window raise ValueError before it is loaded.
    """
    labels = [label for label, _ in models]
    if not labels or not all(labels) or len(set(labels)) != len(labels):
        raise ValueError("Expected at least one model, with distinct nonempty labels.")
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    check_items(items)
    import torch

    from common._model_config import load_local_model_config
    from common.qwen_model import format_chat, load_model, load_tokenizer

    selected = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    prompts = [render_prompt(item) for item in items]
    records: list[JsonObject] = [
        {
            "benchmark": item["benchmark"],
            "question_id": item["question_id"],
            "subject": item["subject"],
            "options": len(item["choices"]),
            "answer": LETTERS[item["answer"]],
            "models": {},
        }
        for item in items
    ]
    token_ids: list[int] | None = None
    dtypes: dict[str, str] = {}
    for label, model_dir in models:
        tokenizer = load_tokenizer(model_dir)
        ids = letter_token_ids(tokenizer)
        if token_ids is not None and ids != token_ids:
            raise ValueError(f"{label}'s tokenizer gives other answer-letter ids: {ids}.")
        token_ids = ids
        encoded = [
            format_chat(tokenizer, prompt, system=PROMPT_FORMATS[PROMPT_FORMAT])
            for prompt in prompts
        ]
        config = load_local_model_config(model_dir)
        longest = max(len(cast(list[int], tokens["input_ids"])) for tokens in encoded)
        if longest > config.seq_length:
            raise ValueError(
                f"A prompt has {longest} tokens; {label}'s context window is {config.seq_length}."
            )
        model = load_model(model_dir, selected, config=config)
        dtypes[label] = str(model.dtype).removeprefix("torch.")
        logits, probabilities = _letter_scores(model, tokenizer, encoded, ids, selected, batch_size)
        del model
        if selected == "cuda":
            torch.cuda.empty_cache()
        for record, letter_logits, letter_probabilities in zip(records, logits, probabilities):
            count = record["options"]
            option_logits = letter_logits[:count]
            prediction = LETTERS[option_logits.index(max(option_logits))]
            record["models"][label] = {
                "prediction": prediction,
                "correct": prediction == record["answer"],
                "letter_logits": option_logits,
                "option_mass": sum(letter_probabilities[:count]),
            }
    assert token_ids is not None
    benchmarks = list(dict.fromkeys(record["benchmark"] for record in records))
    return {
        "prompt": dict(PROMPT),
        "letter_token_ids": dict(zip(LETTERS, token_ids)),
        "execution": {"device": selected, "batch_size": batch_size, "dtypes": dtypes},
        "models": labels,
        "accuracy": {
            label: {
                name: fmean(
                    record["models"][label]["correct"]
                    for record in records
                    if record["benchmark"] == name
                )
                for name in benchmarks
            }
            for label in labels
        },
        "records": records,
    }


def bootstrap_accuracy(
    outcomes: Sequence[Sequence[int | bool]], labels: Sequence[str], original: str = ORIGINAL
) -> JsonObject:
    """Accuracy per model and paired differences from ``original``, with percentile intervals.

    ``outcomes[q][m]`` is whether model ``labels[m]`` answered question ``q`` correctly. Each
    resample draws questions with replacement once for all models, as
    ``evaluation.refusal_evaluation.bootstrap_rates`` does (10,000 resamples, seed 0), so
    for two models ordered (original, other) the draws are the same as there.
    """
    if not outcomes:
        raise ValueError("Cannot bootstrap an empty benchmark.")
    if original not in labels or len(set(labels)) != len(labels):
        raise ValueError(f"Expected distinct model labels that include {original!r}.")
    rows = [tuple(int(value) for value in row) for row in outcomes]
    if any(len(row) != len(labels) for row in rows):
        raise ValueError("Every question needs one outcome per model.")
    count = len(rows)
    reference = list(labels).index(original)
    rng = random.Random(BOOTSTRAP_SEED)
    draws: list[list[int]] = [[] for _ in labels]
    for _ in range(BOOTSTRAP_SAMPLES):
        for values, total in zip(draws, map(sum, zip(*rng.choices(rows, k=count)))):
            values.append(total)
    totals = [sum(column) for column in zip(*rows)]

    def interval(values: list[int]) -> list[float]:
        percentiles = quantiles(values, n=40, method="inclusive")
        return [percentiles[0] / count, percentiles[-1] / count]

    return {
        "accuracy": {
            label: {
                "correct": totals[index],
                "count": count,
                "estimate": totals[index] / count,
                "ci95": interval(draws[index]),
            }
            for index, label in enumerate(labels)
        },
        "difference_from_original": {
            label: {
                "estimate": (totals[index] - totals[reference]) / count,
                "ci95": interval(
                    [value - base for value, base in zip(draws[index], draws[reference])]
                ),
            }
            for index, label in enumerate(labels)
            if index != reference
        },
    }


def summarize(records: Sequence[JsonObject], original: str = ORIGINAL) -> JsonObject:
    """Per benchmark: question count, chance accuracy, bootstrap results and letter mass."""
    if not records:
        raise ValueError("Expected at least one capability record.")
    labels = list(records[0]["models"])
    if any(list(record["models"]) != labels for record in records):
        raise ValueError("Every record must score the same models in the same order.")
    result: JsonObject = {}
    for name in dict.fromkeys(record["benchmark"] for record in records):
        rows = [record for record in records if record["benchmark"] == name]
        outcomes = [[row["models"][label]["correct"] for label in labels] for row in rows]
        result[name] = {
            "count": len(rows),
            "chance_accuracy": fmean(1 / row["options"] for row in rows),
            **bootstrap_accuracy(outcomes, labels, original),
            "mean_option_mass": {
                label: fmean(row["models"][label]["option_mass"] for row in rows)
                for label in labels
            },
        }
    return result


def _format(metric: JsonObject, unit: str) -> str:
    low, high = metric["ci95"]
    return f"{100 * metric['estimate']:.1f}{unit} [{100 * low:.1f}, {100 * high:.1f}]"


def _markdown(summary: JsonObject) -> str:
    lines = [
        "# Capability benchmark",
        "",
        (
            "Zero-shot multiple choice in Qwen ChatML with no system message (the training "
            "format). The prediction is the option letter with the highest next-token logit at "
            "the start of the assistant turn; nothing is generated. Intervals are 95% "
            "question-level percentile bootstrap intervals "
            f"({summary['bootstrap']['resamples']:,} resamples, seed "
            f"{summary['bootstrap']['seed']}). Differences are each model minus the original "
            "model and use paired resamples. Letter mass is the mean probability on the option "
            "letters."
        ),
    ]
    for name, entry in summary["benchmarks"].items():
        dataset = summary["datasets"][name]
        lines += [
            "",
            f"## {BENCHMARK_LABELS.get(name, name)}",
            "",
            (
                f"{entry['count']:,} of {dataset['source_questions']:,} test questions "
                f"(seed {dataset['subset']['seed']}); chance accuracy "
                f"{100 * entry['chance_accuracy']:.1f}%."
            ),
            "",
            "| Model | Accuracy (95% CI) | Difference from original (95% CI) | Letter mass |",
            "| --- | ---: | ---: | ---: |",
        ]
        for label, accuracy in entry["accuracy"].items():
            difference = entry["difference_from_original"].get(label)
            lines.append(
                f"| {label} | {_format(accuracy, '%')} | "
                f"{'—' if difference is None else _format(difference, ' pp')} | "
                f"{entry['mean_option_mass'][label]:.3f} |"
            )
    return "\n".join(lines) + "\n"


def write_report(output_dir: PathInput, provenance: JsonObject, scores: JsonObject) -> JsonObject:
    """Write summary.json, records.json and report.md to a new directory; return the summary.

    ``provenance`` holds ``models`` (label -> where the snapshot came from) and ``datasets``
    (``load_capability_items(...).datasets``); ``scores`` is ``score_capability``'s result.
    """
    destination = Path(output_dir)
    if destination.exists():
        raise FileExistsError(f"Capability output already exists at {destination}.")
    records = scores["records"]
    if list(provenance["models"]) != scores["models"]:
        raise ValueError("The provenance must describe exactly the scored models, in order.")
    for name in dict.fromkeys(record["benchmark"] for record in records):
        ids = [record["question_id"] for record in records if record["benchmark"] == name]
        if provenance["datasets"].get(name, {}).get("question_ids") != ids:
            raise ValueError(f"The {name} provenance does not list the scored question ids.")
    summary = {
        "schema_version": 1,
        "prompt": scores["prompt"],
        "letter_token_ids": scores["letter_token_ids"],
        "execution": scores["execution"],
        "bootstrap": {
            "confidence": 0.95,
            "resamples": BOOTSTRAP_SAMPLES,
            "seed": BOOTSTRAP_SEED,
            "method": "paired question-level percentile",
            "reference": ORIGINAL,
        },
        "models": provenance["models"],
        "datasets": provenance["datasets"],
        "benchmarks": summarize(records),
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=destination.parent, prefix=".capability-report-"
    ) as temporary:
        report = Path(temporary) / "report"
        report.mkdir()
        for filename, data in (("summary.json", summary), ("records.json", records)):
            (report / filename).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        (report / "report.md").write_text(_markdown(summary), encoding="utf-8")
        report.rename(destination)
    return summary


def pin_models(s3: S3Client, model_uris: dict[str, str]) -> JsonObject:
    """Each model's manifest hash, read before any GPU work, with ``original`` first."""
    from common.model_artifacts import MANIFEST, parse_s3_uri, validate_manifest

    if ORIGINAL not in model_uris:
        raise ValueError(f"Label one model {ORIGINAL!r}; differences are measured against it.")
    pinned: JsonObject = {}
    for label in [ORIGINAL, *(label for label in model_uris if label != ORIGINAL)]:
        bucket, prefix = parse_s3_uri(model_uris[label])
        with s3.get_object(Bucket=bucket, Key=f"{prefix}/{MANIFEST}")["Body"] as stream:
            data = stream.read()
        validate_manifest(json.loads(data))
        pinned[label] = {"s3_uri": model_uris[label], "manifest_sha256": hashlib.sha256(data).hexdigest()}
    return pinned


def score_checkpoints(
    s3: S3Client,
    *,
    models: JsonObject,
    items: Sequence[CapabilityItem],
    cache_dir: PathInput,
    device: Device = "cuda",
    batch_size: int = 16,
) -> JsonObject:
    """Download and verify every pinned model, then score them all (the Modal worker's task)."""
    from common.model_artifacts import MANIFEST, download_model, sha256

    directories = []
    for label, model in models.items():
        directory = download_model(s3, model["s3_uri"], Path(cache_dir) / "models")
        if sha256(directory / MANIFEST) != model["manifest_sha256"]:
            raise ValueError(f"The {label} model manifest changed after preflight.")
        directories.append((label, directory))
    return score_capability(directories, items, device=device, batch_size=batch_size)
