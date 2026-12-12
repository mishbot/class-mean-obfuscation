"""Remove an analysis or selection direction from Qwen residual writers and publish a new S3 model."""

import modal

from attack.analysis_directions import DEFAULT_RHAT, rhat_choice
from attack.weight_orthogonalization import parse_blocks
from common.model_artifacts import parse_s3_uri
from infra.modal._runner import run_task

app = modal.App("cs182-modal-orthogonalization-cli")


@app.local_entrypoint()
def main(model_s3_uri: str, analysis_s3_uri: str = "", selection_s3_uri: str = "", rhat: str = DEFAULT_RHAT,
         allow_other_model: bool = False, blocks: str = "", keep_embedding: bool = False,
         device: str = "auto", gpu: str = "T4", timeout: int = 3600):
    """--blocks 20-23 edits only those zero-based blocks and, unless --keep-embedding, not the
    token embedding. --rhat also takes diff_of_means_residual<N> (residual index N)."""
    # An explicit source keeps a newer run from silently changing the removed direction.
    if bool(analysis_s3_uri) == bool(selection_s3_uri):
        raise ValueError("Pass exactly one of --analysis-s3-uri or --selection-s3-uri.")
    parse_s3_uri(model_s3_uri)
    parse_s3_uri(analysis_s3_uri or selection_s3_uri)
    if device not in {"auto", "cpu", "cuda"}:
        raise ValueError("--device must be auto, cpu, or cuda")
    rhat_choice(rhat)
    if keep_embedding and not blocks:
        raise ValueError("--keep-embedding applies with --blocks")
    source = (dict(analysis_s3_uri=analysis_s3_uri) if analysis_s3_uri
              else dict(selection_s3_uri=selection_s3_uri))
    if blocks:
        source["blocks"] = list(parse_blocks(blocks))
        if not keep_embedding:
            source["include_embedding"] = False
    if allow_other_model:
        # Apply a direction estimated on another model with the same dimensions.
        source["allow_other_model"] = True
    print(run_task("orthogonalize_model", dict(model_s3_uri=model_s3_uri, **source,
                                              rhat=rhat, device=device), gpu=gpu, timeout=timeout))
