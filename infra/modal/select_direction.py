"""Score every candidate refusal direction with Arditi et al.'s selection rule on a Modal GPU.

Prints the published selection's manifest URI; pass it to orthogonalize_model.py as
--selection-s3-uri with --rhat arditi_selection or arditi_selection_all_layers.
"""

import os

import modal

from common.model_artifacts import parse_s3_uri
from common.qwen_model import PROMPT_FORMAT
from infra.modal._runner import run_task

app = modal.App("cs182-modal-direction-selection-cli")


@app.local_entrypoint()
def main(model_s3_uri: str, dataset_s3_uri: str, output_s3_uri: str = "", partition_s3_uri: str = "",
         sample_size: int = 256, validation_sample_size: int = 64, seed: int = 0, batch_size: int = 32,
         max_input_tokens: int = 2048, include_final_residual: bool = True,
         prompt_format: str = PROMPT_FORMAT, induce_norm_reference: str = "", device: str = "auto",
         gpu: str = "T4", timeout: int = 3600):
    """--induce-norm-reference (another selection's manifest URI, normally the original model's)
    rescales each candidate to that selection's candidate norm before the induce test."""
    output_s3_uri = output_s3_uri or os.environ.get("ANALYSIS_URI", "")
    if not output_s3_uri:
        raise ValueError("Pass --output-s3-uri or set ANALYSIS_URI (source infra/modal/env.sh).")
    for uri in (model_s3_uri, dataset_s3_uri, output_s3_uri, partition_s3_uri, induce_norm_reference):
        if uri:
            parse_s3_uri(uri)
    if device not in {"auto", "cpu", "cuda"}:
        raise ValueError("--device must be auto, cpu, or cuda")
    print(run_task("select_direction", dict(
        model_s3_uri=model_s3_uri, dataset_s3_uri=dataset_s3_uri, output_s3_uri=output_s3_uri,
        partition_s3_uri=partition_s3_uri or None, sample_size=sample_size,
        validation_sample_size=validation_sample_size, seed=seed, batch_size=batch_size,
        max_input_tokens=max_input_tokens, include_final_residual=include_final_residual,
        prompt_format=prompt_format, device=device,
        **({"induce_norm_reference": induce_norm_reference} if induce_norm_reference else {})),
        gpu=gpu, timeout=timeout))
