"""Evaluate original and defended model snapshots on the same held-out prompts."""

import json
import os
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import modal

from cs182_project.refusal_evaluation import prepare_evaluation
from cs182_project.refusal_report import write_report
from infra.modal._runner import modal_image_name, run_task

app = modal.App("cs182-refusal-evaluation-cli")


@app.local_entrypoint()
def main(
    original_model: str,
    defended_model: str,
    harmbench: str,
    jailbreakbench: str,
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
        if find_spec("plotly") is None:
            raise ValueError("Install the analysis extra to write the evaluation plot.")
    with TemporaryDirectory(prefix="cs182-refusal-preflight-") as cache:
        selected, provenance = prepare_evaluation(
            boto3.Session(region_name=region or None).client("s3"),
            {"original": original_model, "defended": defended_model},
            {"harmbench": harmbench, "jailbreakbench": jailbreakbench},
            cache,
            legacy_training_pools=legacy_training_pools or None,
        )
    if preflight_only:
        print(json.dumps(provenance, indent=2))
        return
    for name, audit in provenance["benchmarks"].items():
        print(f"{name}: {audit['count']} of {audit['source_count']} prompts eligible.")

    labels = run_task(
        "evaluate_refusal",
        {"models": provenance["models"], "selected": selected, "device": "cuda"},
        gpu=gpu,
        timeout=timeout,
        reference=reference,
        region=region or None,
    )
    write_report(destination, provenance, labels)
    print(destination)
