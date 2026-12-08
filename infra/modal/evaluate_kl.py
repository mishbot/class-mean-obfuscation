"""Held-out KL(original || fine-tuned) on benign validation prompts."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import modal

from common.report_paths import FINE_TUNED, ORIGINAL
from evaluation.kl_evaluation import (
    BATCH_SIZE,
    MAX_NEW_TOKENS,
    MAX_PROMPTS,
    SAMPLE_SEED,
    prepare_kl_evaluation,
)
from evaluation.kl_report import write_kl_report
from infra.modal._runner import modal_image_name, run_task

app = modal.App("cs182-kl-evaluation-cli")


@app.local_entrypoint()
def main(
    original_model: str,
    fine_tuned_model: str,
    dataset: str = "",
    partition: str = "",
    max_prompts: int = MAX_PROMPTS,
    seed: int = SAMPLE_SEED,
    max_new_tokens: int = MAX_NEW_TOKENS,
    batch_size: int = BATCH_SIZE,
    output: str = "",
    runtime_image: str = "",
    region: str = "",
    gpu: str = "T4",
    timeout: int = 3600,
    preflight_only: bool = False,
    legacy_training_pools: str = "",
) -> None:
    import boto3

    destination = Path(output).expanduser()
    reference = runtime_image or os.environ.get("CS182_MODAL_IMAGE", "")
    if not 1 <= max_new_tokens <= 1024 or batch_size < 1 or seed < 0:
        raise ValueError(
            "Expected 1-1024 new tokens, a positive batch size and a nonnegative seed."
        )
    if not preflight_only:
        if not output:
            raise ValueError("Pass --output to select the evaluation report directory.")
        if destination.exists():
            raise FileExistsError(f"Evaluation output already exists at {destination}.")
        if not reference:
            raise ValueError("Set CS182_MODAL_IMAGE or pass --runtime-image.")
        modal_image_name(reference)
        if not 1 <= timeout <= 86400:
            raise ValueError("--timeout must be between 1 and 86400 seconds.")
    with TemporaryDirectory(prefix="cs182-kl-preflight-") as cache:
        prompts, provenance = prepare_kl_evaluation(
            boto3.Session(region_name=region or None).client("s3"),
            {ORIGINAL: original_model, FINE_TUNED: fine_tuned_model},
            cache,
            dataset_uri=dataset or None,
            partition=partition or None,
            legacy_training_pools=legacy_training_pools or None,
            max_prompts=max_prompts,
            seed=seed,
        )
    if preflight_only:
        print(json.dumps(provenance, indent=2))
        return
    audit = provenance["prompts"]
    print(f"Scoring {audit['count']} of {audit['eligible']} eligible held-out benign prompts.")
    result = run_task(
        "evaluate_kl",
        {
            "models": provenance["models"],
            "prompts": prompts,
            "device": "cuda",
            "max_new_tokens": max_new_tokens,
            "batch_size": batch_size,
        },
        gpu=gpu,
        timeout=timeout,
        reference=reference,
        region=region or None,
    )
    summary = write_kl_report(destination, provenance, result, prompts)
    kl = summary["results"]["kl_per_token"]
    print(f"KL per token: {kl['estimate']:.4f} [{kl['ci95'][0]:.4f}, {kl['ci95'][1]:.4f}]")
    print(destination)
