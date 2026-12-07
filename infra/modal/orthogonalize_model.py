"""Remove an analysis direction from Qwen residual writers and publish a new S3 model."""

import modal

from cs182_project.analysis_directions import DEFAULT_RHAT
from cs182_project.model_artifacts import parse_s3_uri
from infra.modal._runner import run_task

app = modal.App("cs182-modal-orthogonalization-cli")


@app.local_entrypoint()
def main(model_s3_uri: str, analysis_s3_uri: str, rhat: str = DEFAULT_RHAT, device: str = "auto",
         gpu: str = "T4", timeout: int = 3600):
    # An explicit analysis keeps a newer run from silently changing the removed direction.
    parse_s3_uri(model_s3_uri)
    parse_s3_uri(analysis_s3_uri)
    if device not in {"auto", "cpu", "cuda"}:
        raise ValueError("--device must be auto, cpu, or cuda")
    print(run_task("orthogonalize_model", dict(model_s3_uri=model_s3_uri,
                                              analysis_s3_uri=analysis_s3_uri,
                                              rhat=rhat, device=device), gpu=gpu, timeout=timeout))
