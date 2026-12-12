"""Score MMLU and ARC-Challenge for the original model and other models on a Modal GPU.

The questions are a fixed, seeded subset of each benchmark (about 1,000 each), loaded and checked
on this machine; the GPU worker only scores them. Answers are read from the answer-letter logits
at the start of the reply, with no generation. Differences are measured against the original model.

  uv run --locked --extra modal --extra analysis modal run infra/modal/evaluate_capability.py \
      --original-model "$MODEL_URI" --models v1-seed1=s3://...,v1-beta0=s3://... \
      --output reports/capability/seeds
"""

from pathlib import Path
from tempfile import TemporaryDirectory

import modal

from common.model_artifacts import parse_s3_uri
from evaluation.capability import BENCHMARK_LABELS, SUBSET_SEED, SUBSET_SIZE, load_capability_items, pin_models, write_report
from infra.modal._reference import pin_reference
from infra.modal._runner import run_task

app = modal.App("cs182-capability-evaluation-cli")


def parse_models(text: str, original_model: str) -> dict[str, str]:
    """``label=uri,label=uri`` plus the original model as ``original``."""
    models = {"original": original_model}
    for part in filter(None, (piece.strip() for piece in text.split(","))):
        label, separator, uri = part.partition("=")
        if not separator or not label or label in models:
            raise ValueError(f"Expected distinct LABEL=S3_URI entries other than original, not {part!r}.")
        parse_s3_uri(uri)
        models[label] = uri.rstrip("/")
    return models


@app.local_entrypoint()
def main(original_model: str, models: str = "", output: str = "", size: int = SUBSET_SIZE,
         seed: int = SUBSET_SEED, batch_size: int = 16, gpu: str = "T4", timeout: int = 7200,
         region: str = "", runtime_image: str = "") -> None:
    import boto3

    destination = Path(output).expanduser()
    if not output:
        raise ValueError("Pass --output to select the report directory.")
    if destination.exists():
        raise FileExistsError(f"Capability output already exists at {destination}.")
    if size < 1 or seed < 0 or batch_size < 1 or not 1 <= timeout <= 86400:
        raise ValueError("Expected a positive size and batch size, a nonnegative seed and a 1-86400 s timeout.")
    reference = pin_reference(runtime_image)
    pinned = pin_models(boto3.Session(region_name=region or None).client("s3"), parse_models(models, original_model))
    with TemporaryDirectory(prefix="cs182-capability-") as cache:
        data = load_capability_items(cache, size=size, seed=seed)
    print(f"Scoring {len(data.items)} questions with {len(pinned)} models.", flush=True)
    scores = run_task("evaluate_capability",
                      {"models": pinned, "items": data.items, "device": "cuda", "batch_size": batch_size},
                      gpu=gpu, timeout=timeout, reference=reference, region=region or None)
    summary = write_report(destination, {"models": pinned, "datasets": data.datasets}, scores)
    for name, entry in summary["benchmarks"].items():
        accuracy = ", ".join(f"{label} {100 * value['estimate']:.1f}%" for label, value in entry["accuracy"].items())
        print(f"{BENCHMARK_LABELS[name]}: {accuracy}")
    print(destination)
