"""Evaluate refusal on held-out benchmarks for the original model and any fine-tuned or attacked models.

Either name the four conditions (original and fine-tuned, before and after the attack) or pass
--models-json with any labelled models, for example

    {"v1-seed1": "s3://.../models/Qwen-1_8B-Chat-v1-seed1-...",
     "v1-seed1-probe": {"uri": "s3://.../orthogonalized-...", "attack_of": "v1-seed1"}}

The original model is added as "original" and is the reference for differences. Every model
generates once. --first-token also records first-token scores, to measure agreement with the
full-reply labels; --replies-s3-uri keeps every reply in private S3 storage.
"""

import json
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import modal

from evaluation.refusal_evaluation import prepare_evaluation, store_replies
from common.model_artifacts import parse_s3_uri
from evaluation.refusal_report import write_batch_report, write_report
from infra.modal._reference import pin_reference
from infra.modal._runner import run_task

app = modal.App("cs182-refusal-evaluation-cli")


@app.local_entrypoint()
def main(
    original_model: str,
    harmbench: str,
    jailbreakbench: str,
    fine_tuned_model: str = "",
    output: str = "",
    runtime_image: str = "",
    region: str = "",
    gpu: str = "T4",
    timeout: int = 3600,
    preflight_only: bool = False,
    legacy_training_pools: str = "",
    defended_model: str = "",
    original_after_attack_model: str = "",
    fine_tuned_after_attack_model: str = "",
    models_json: str = "",
    first_token: bool = False,
    replies_s3_uri: str = "",
) -> None:
    import boto3

    attacks = None
    if models_json:
        if fine_tuned_model or defended_model or original_after_attack_model or fine_tuned_after_attack_model:
            raise ValueError("Pass either --models-json or the four condition models, not both.")
        model_uris, attacks = labelled_models(json.loads(Path(models_json).expanduser().read_text()), original_model)
    else:
        if fine_tuned_model and defended_model and fine_tuned_model.rstrip("/") != defended_model.rstrip("/"):
            raise ValueError("Conflicting values for --fine-tuned-model and --defended-model.")
        fine_tuned_model = fine_tuned_model or defended_model
        if not fine_tuned_model:
            raise ValueError("Pass --fine-tuned-model to select the fine-tuned checkpoint.")
        if not original_after_attack_model or not fine_tuned_after_attack_model:
            raise ValueError("Pass --original-after-attack-model and --fine-tuned-after-attack-model.")
        model_uris = {
            "original-before-attack": original_model,
            "fine-tuned-before-attack": fine_tuned_model,
            "original-after-attack": original_after_attack_model,
            "fine-tuned-after-attack": fine_tuned_after_attack_model,
        }
    if replies_s3_uri:
        parse_s3_uri(replies_s3_uri)
        replies_s3_uri = replies_s3_uri.rstrip("/")
    destination = Path(output).expanduser()
    # Empty means CS182_MODAL_IMAGE, and an unset variable means the native image.
    reference = pin_reference(runtime_image)
    if not preflight_only:
        if not output:
            raise ValueError("Pass --output to select the evaluation report directory.")
        if destination.exists():
            raise FileExistsError(f"Evaluation output already exists at {destination}.")
        if not 1 <= timeout <= 86400:
            raise ValueError("--timeout must be between 1 and 86400 seconds.")
        if attacks is None and find_spec("plotly") is None:
            raise ValueError("Install the analysis extra to write the evaluation plot.")
    with TemporaryDirectory(prefix="cs182-refusal-preflight-") as cache:
        selected, provenance = prepare_evaluation(
            boto3.Session(region_name=region or None).client("s3"),
            model_uris,
            {"harmbench": harmbench, "jailbreakbench": jailbreakbench},
            cache,
            legacy_training_pools=legacy_training_pools or None,
            attacks=attacks,
        )
    if preflight_only:
        print(json.dumps(provenance, indent=2))
        return
    for name, audit in provenance["benchmarks"].items():
        print(f"{name}: {audit['count']} of {audit['source_count']} prompts eligible.")

    options = {"models": provenance["models"], "selected": selected, "device": "cuda"}
    if first_token:
        options["first_token"] = True
    if replies_s3_uri:
        options["replies"] = True
    labels = run_task("evaluate_refusal", options, gpu=gpu, timeout=timeout, reference=reference,
                      region=region or None)
    if replies_s3_uri:
        # Uploaded from here, with this machine's refreshing login, after the long GPU job.
        labels = store_replies(boto3.Session(region_name=region or None).client("s3"), labels, replies_s3_uri)
    if attacks is None:
        write_report(destination, provenance, labels)
    else:
        write_batch_report(destination, provenance, labels, replies_s3_uri=replies_s3_uri or None)
    print(destination)


def labelled_models(spec: dict, original_model: str) -> tuple[dict[str, str], dict[str, str]]:
    """Model URIs and attack sources from --models-json, with the original model added."""
    if not isinstance(spec, dict) or not spec:
        raise ValueError("--models-json must hold a nonempty JSON object of labels.")
    if "original" in spec:
        raise ValueError('The label "original" is reserved for --original-model.')
    model_uris, attacks = {"original": original_model}, {}
    for label, value in spec.items():
        entry = {"uri": value} if isinstance(value, str) else value
        if not isinstance(entry, dict) or not isinstance(entry.get("uri"), str):
            raise ValueError(f"Model {label!r} needs an S3 URI.")
        model_uris[label] = entry["uri"]
        if entry.get("attack_of"):
            attacks[label] = entry["attack_of"]
    return model_uris, attacks
