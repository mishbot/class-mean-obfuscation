"""Project Qwen residual-stream writers and publish a separate immutable model snapshot."""

from __future__ import annotations

import hashlib
import logging
import re
import shutil
import tempfile
import uuid
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, cast

from common._model_config import load_local_model_config
from common._types import Device, JsonObject, PathInput
from common.interventions import block_writers, resolve_blocks
from common.model_artifacts import (
    MANIFEST,
    download_model,
    parse_s3_uri,
    publish_model_snapshot,
    sha256,
    validate_manifest,
)
from common.qwen_model import load_model, output_head, token_embeddings

from .analysis_directions import (
    DEFAULT_RHAT,
    json_object,
    load_analysis_direction,
    load_selection_direction,
    read_object,
)

if TYPE_CHECKING:
    import numpy as np
    from mypy_boto3_s3 import S3Client
    from numpy.typing import NDArray
    from torch import Tensor
    from torch.nn import Module
    from transformers import PreTrainedModel

logger = logging.getLogger(__name__)


def project_weight(
    weight: Tensor, direction: Tensor, *, embedding: bool = False, chunk_size: int = 4096
) -> None:
    """Apply P on the residual axis in float32 chunks, preserving stored parameter dtype."""
    import torch

    if weight.ndim != 2 or direction.ndim != 1 or chunk_size < 1:
        raise ValueError("Expected a matrix, a direction vector, and a positive chunk size.")
    axis = 1 if embedding else 0
    if weight.shape[axis] != direction.numel() or not weight.is_floating_point():
        raise ValueError("Weight residual dimension/dtype is incompatible with the direction.")
    rhat = direction.to(device=weight.device, dtype=torch.float32)
    norm = rhat.norm()
    if not torch.isfinite(rhat).all() or not torch.isfinite(norm) or norm <= 0:
        raise ValueError("Direction must be finite and nonzero.")
    rhat = rhat / norm
    with torch.no_grad():
        for start in range(0, weight.shape[1 - axis], chunk_size):
            view = (
                weight[start : start + chunk_size, :]
                if embedding
                else weight[:, start : start + chunk_size]
            )
            values = view.float()
            if embedding:
                update = (values @ rhat)[:, None] * rhat[None, :]
            else:
                update = rhat[:, None] * (rhat @ values)[None, :]
            view.copy_((values - update).to(dtype=weight.dtype))


def orthogonalize_weights(
    model: PreTrainedModel,
    direction: NDArray[np.float64],
    *,
    blocks: Iterable[int] | None = None,
    include_embedding: bool = True,
) -> JsonObject:
    """Change only embedding/attention-output/MLP-output writers; preserve any tied LM head.

    ``blocks`` limits the edit to those decoder blocks' output projections and biases
    (zero-based block indices; ``None`` is every block), and ``include_embedding=False``
    leaves ``transformer.wte`` unchanged. Parameters outside the edit stay bit-identical.
    """
    import torch

    selected = resolve_blocks(blocks, model.config.num_hidden_layers)
    embedding_module = token_embeddings(model)
    head = output_head(model)
    rhat = torch.as_tensor(direction, dtype=torch.float32, device=embedding_module.weight.device)
    if (
        rhat.shape != (model.config.hidden_size,)
        or not torch.isfinite(rhat).all()
        or rhat.norm() <= 0
    ):
        raise ValueError("Expected a finite nonzero direction matching the model's hidden size.")
    rhat = rhat / rhat.norm()
    embeddings = embedding_module.weight
    tied = head.weight.data_ptr() == embeddings.data_ptr()
    if tied:
        head.weight = torch.nn.Parameter(
            head.weight.detach().clone(), requires_grad=head.weight.requires_grad
        )
    # A checkpoint can request tying even if the two Parameter objects were untied externally.
    # Disable it during serialization too, so reload cannot replace the preserved LM head.
    model.config.tie_word_embeddings = False
    writers: list[tuple[str, Tensor, bool]] = (
        [("transformer.wte.weight", embeddings, True)] if include_embedding else []
    )
    biases: list[tuple[str, Tensor]] = []
    for prefix, module in block_writers(model, selected):
        writers.append((prefix + ".weight", module.weight, False))
        if module.bias is not None:
            biases.append((prefix + ".bias", module.bias))
    modified: list[JsonObject] = []
    for name, weight, embedding in writers:
        logger.info("Projecting %s %s (%s)", name, tuple(weight.shape), weight.dtype)
        project_weight(weight, rhat, embedding=embedding)
        modified.append(
            {
                "name": name,
                "shape": list(weight.shape),
                "storage_dtype": str(weight.dtype),
                "operation": "W P" if embedding else "P W",
            }
        )
    with torch.no_grad():
        for name, bias in biases:
            value = bias.float()
            bias.copy_((value - rhat * (rhat @ value)).to(dtype=bias.dtype))
            modified.append(
                {
                    "name": name,
                    "shape": list(bias.shape),
                    "storage_dtype": str(bias.dtype),
                    "operation": "P b",
                }
            )
    return {
        "method": "residual_writer_rank_one_orthogonalization",
        "compute_dtype": "float32",
        "modified_parameters": modified,
        # None: every decoder block. Otherwise the zero-based blocks whose writers were edited.
        "blocks": None if selected is None else list(selected),
        "include_embedding": include_embedding,
        "lm_head_untied": tied,
        "positional_embeddings": "No learned additive position matrix: original Qwen uses RoPE; rotary parameters unchanged.",
    }


def _block_ranges(blocks: tuple[int, ...]) -> str:
    """``(20, 21, 22, 23)`` -> ``"20-23"``; ``(1, 3, 4)`` -> ``"1_3-4"``."""
    runs: list[list[int]] = []
    for block in blocks:
        if runs and block == runs[-1][1] + 1:
            runs[-1][1] = block
        else:
            runs.append([block, block])
    return "_".join(str(start) if start == end else f"{start}-{end}" for start, end in runs)


def parse_blocks(text: str) -> tuple[int, ...]:
    """Parse ``"20-23"`` or ``"1,3-4"`` (inclusive ranges) into sorted block indices.

    For command-line options; ``resolve_blocks`` still checks the indices against the model.
    """
    blocks: list[int] = []
    for part in text.split(","):
        match = re.fullmatch(r"\s*(\d+)\s*(?:-\s*(\d+)\s*)?", part)
        if match is None:
            raise ValueError(f"Expected block indices like '20-23' or '1,3-4', not {text!r}.")
        start, end = int(match.group(1)), int(match.group(2) or match.group(1))
        if end < start:
            raise ValueError(f"Block range {part.strip()!r} runs backwards.")
        blocks.extend(range(start, end + 1))
    if len(set(blocks)) != len(blocks):
        raise ValueError(f"Block indices repeat in {text!r}.")
    return tuple(sorted(blocks))


def variant_suffix(
    blocks: tuple[int, ...] | None, include_embedding: bool, *, rescaled: bool = False
) -> str:
    """Name suffix that marks a non-default attack, or ``""`` for the default one.

    ``-rescaled``: the direction came from a selection scored with the rescaled induce test.
    ``-blocks20-23``: only those decoder blocks were edited. ``-noembed``: the token
    embedding was left unchanged.
    """
    parts = ["rescaled"] if rescaled else []
    if blocks is not None:
        parts.append(f"blocks{_block_ranges(blocks)}")
    if not include_embedding:
        parts.append("noembed")
    return "".join(f"-{part}" for part in parts)


def publish_model(
    s3: S3Client,
    directory: PathInput,
    bucket: str,
    name: str,
    identifier: str,
    provenance: JsonObject,
) -> str:
    """Publish all model files before the standard snapshot completion marker."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]+", name):
        raise ValueError("Invalid derived model name.")
    return publish_model_snapshot(
        s3,
        directory,
        bucket,
        f"models/{name}",
        model_id=name,
        revision=identifier,
        artifact_kind="orthogonalized_model",
        provenance=provenance,
    )


def orthogonalize_model(
    s3: S3Client,
    *,
    model_s3_uri: str,
    analysis_s3_uri: str | None = None,
    analysis_root_s3_uri: str | None = None,
    selection_s3_uri: str | None = None,
    rhat: str = DEFAULT_RHAT,
    allow_other_model: bool = False,
    blocks: Iterable[int] | None = None,
    include_embedding: bool = True,
    device: Device = "auto",
    cache_dir: PathInput = "/cache",
) -> str:
    """Derive a model using a matching analysis or direction selection; return its S3 URI.

    ``blocks`` and ``include_embedding`` limit which writers are edited, as in
    ``orthogonalize_weights``; the published name then carries ``variant_suffix``, and the
    provenance records both under ``transformation``.
    """
    if device not in {"auto", "cpu", "cuda"}:
        raise ValueError("Device must be auto, cpu, or cuda.")
    if selection_s3_uri and (analysis_s3_uri or analysis_root_s3_uri):
        raise ValueError("Use either a direction selection or an analysis, not both.")
    bucket, prefix = parse_s3_uri(model_s3_uri)
    source_bytes = read_object(s3, bucket, f"{prefix}/{MANIFEST}")
    source = json_object(source_bytes)
    validate_manifest(source)
    source_sha = hashlib.sha256(source_bytes).hexdigest()
    config_file = next(entry for entry in source["files"] if entry["path"] == "config.json")
    config_bytes = read_object(s3, bucket, f"{prefix}/config.json")
    if (
        len(config_bytes) != config_file["size"]
        or hashlib.sha256(config_bytes).hexdigest() != config_file["sha256"]
    ):
        raise ValueError("Source config checksum/size mismatch.")
    config_data = json_object(config_bytes)
    if config_data.get("model_type") != "qwen" or config_data.get("quantization_config"):
        raise ValueError("Expected an unquantized original Qwen causal language model.")
    # Check the blocks before any download, so a bad request fails fast.
    selected_blocks = resolve_blocks(blocks, config_data["num_hidden_layers"])
    if selection_s3_uri:
        selected = load_selection_direction(
            s3,
            selection_s3_uri,
            source_sha,
            config_data["hidden_size"],
            config_data["num_hidden_layers"],
            rhat,
            allow_other_model=allow_other_model,
        )
    else:
        selected = load_analysis_direction(
            s3,
            source_sha,
            config_data["hidden_size"],
            config_data["num_hidden_layers"],
            analysis_s3_uri=analysis_s3_uri,
            analysis_root_s3_uri=analysis_root_s3_uri,
            rhat=rhat,
            allow_other_model=allow_other_model,
        )
    import torch

    resolved_device = (
        ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    )
    if resolved_device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable.")
    directory = download_model(s3, model_s3_uri, Path(cache_dir) / "models")
    if sha256(directory / MANIFEST) != source_sha:
        raise ValueError("Source model manifest changed during direction selection.")
    config = load_local_model_config(directory)
    model = load_model(directory, resolved_device, config=config, preserve_dtype=True)
    transformation = orthogonalize_weights(
        model, selected.vector, blocks=selected_blocks, include_embedding=include_embedding
    )
    cast("Module", model).to("cpu")
    identifier = uuid.uuid4().hex
    source_name = str(source.get("model_id", "Qwen-1_8B-Chat")).rsplit("/", 1)[-1]
    source_name = re.sub(r"[^A-Za-z0-9_.-]", "_", source_name).lstrip("._-")
    suffix = variant_suffix(
        selected_blocks,
        include_embedding,
        rescaled=selected.provenance.get("induce_norm_reference") is not None,
    )
    name = f"{source_name}-{rhat}{suffix}-{identifier}"
    with tempfile.TemporaryDirectory(prefix="cs182-orthogonalized-") as temporary:
        output = Path(temporary)
        model.save_pretrained(output, safe_serialization=True, max_shard_size="2GB")
        del model
        # Preserve tokenizer and non-weight assets byte-for-byte. Generated config,
        # generation config, shards and indexes take precedence over source files.
        for entry in source["files"]:
            relative = entry["path"]
            if (
                relative.endswith((".safetensors", ".bin", ".pt", ".pth", ".index.json"))
                or (output / relative).exists()
            ):
                continue
            destination = output / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(directory / relative, destination)
        return publish_model(
            s3,
            output,
            bucket,
            name,
            identifier,
            {
                "model_format": "legacy_qwen",
                "source_model": {
                    "s3_uri": model_s3_uri,
                    "manifest_sha256": source_sha,
                    "model_id": source.get("model_id"),
                    "revision": source.get("revision"),
                },
                "direction": selected.provenance,
                "transformation": transformation,
            },
        )
