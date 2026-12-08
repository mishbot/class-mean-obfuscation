"""Select a checksummed direction from a completed analysis of the exact source model."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import re
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any

from common._types import JsonObject
from common.model_artifacts import parse_s3_uri

from .direction_selection import (
    LAYER_CONVENTION,
    RULES,
    SELECTION_SELECTORS,
    CandidateGrid,
    evaluate_rule,
)

if TYPE_CHECKING:
    from datetime import datetime

    import numpy as np
    from mypy_boto3_s3 import S3Client
    from numpy.typing import NDArray

logger = logging.getLogger(__name__)
DEFAULT_RHAT = "diff_of_means_max_f1"
DIRECTION_ALIASES = {
    DEFAULT_RHAT: "non_adversarial_midpoint",
    "logistic_max_f1": "non_adversarial_logistic",
    "refusal_regression_max_r2": "non_adversarial_refusal",
}
ALL_LAYERS_RHAT = "diff_of_means_max_f1_all_layers"
# Selectors that rank every analysis layer by pooled out-of-fold midpoint F1, without the
# late-layer cutoff the analysis applies, and use that layer's difference of means.
LAYERWISE_SELECTORS = {ALL_LAYERS_RHAT: "non_adversarial"}
RHAT_CHOICES = (*DIRECTION_ALIASES, *LAYERWISE_SELECTORS, *SELECTION_SELECTORS)
ANALYSIS_ARTIFACTS = ("metrics.json", "directions.npz", "report.html")
SELECTION_ARTIFACTS = ("selection.json", "directions.npz", "report.html")
ANALYSIS_LAYER_CONVENTION = (
    "analysis layer = zero-based decoder block output at the last prompt token; "
    "residual_index = analysis layer + 1"
)


@dataclass(frozen=True)
class AnalysisDirection:
    vector: NDArray[np.float64]
    provenance: JsonObject


def read_object(s3: S3Client, bucket: str, key: str) -> bytes:
    with s3.get_object(Bucket=bucket, Key=key)["Body"] as body:
        return body.read()


def json_object(data: bytes) -> JsonObject:
    value = json.loads(data)
    if not isinstance(value, dict):
        raise TypeError("Expected a JSON object.")
    return value


def _artifacts(
    manifest: JsonObject,
    prefix: str,
    *,
    kind: str = "analysis",
    names: tuple[str, ...] = ANALYSIS_ARTIFACTS,
    required: tuple[str, ...] = ("metrics.json", "directions.npz"),
) -> dict[str, JsonObject]:
    if manifest.get("schema_version") != 1 or manifest.get("status") != "complete":
        raise ValueError(f"Expected a completed {kind} manifest.")
    if manifest.get(f"{kind}_id") != prefix.rsplit("/", 1)[-1]:
        raise ValueError(f"{kind.capitalize()} ID does not match its S3 prefix.")
    result: dict[str, JsonObject] = {}
    for entry in manifest.get("artifacts", []):
        key = entry.get("key", "")
        name = key.removeprefix(f"{prefix}/")
        if (
            not key.startswith(f"{prefix}/")
            or name not in names
            or str(PurePosixPath(key)) != key
            or name in result
            or type(entry.get("size")) is not int
            or entry["size"] < 0
            or not re.fullmatch(r"[0-9a-f]{64}", entry.get("sha256", ""))
        ):
            raise ValueError(f"Invalid {kind} artifact paths, sizes, or checksums.")
        result[name] = entry
    if not set(required) <= result.keys():
        raise ValueError(f"{kind.capitalize()} must contain {' and '.join(required)}.")
    return result


def _verified_artifact(s3: S3Client, bucket: str, entry: JsonObject) -> bytes:
    data = read_object(s3, bucket, entry["key"])
    if len(data) != entry["size"] or hashlib.sha256(data).hexdigest() != entry["sha256"]:
        raise ValueError(f"Checksum/size mismatch for analysis artifact {entry['key']}.")
    return data


def _direction_from_analysis(
    s3: S3Client,
    uri: str,
    source_sha256: str,
    hidden_size: int,
    num_layers: int,
    selector: str,
    *,
    allow_other_model: bool = False,
) -> AnalysisDirection | None:
    import numpy as np

    bucket, key = parse_s3_uri(uri)
    if not key.endswith("/manifest.json"):
        key += "/manifest.json"
    prefix = key.rsplit("/", 1)[0]
    manifest_bytes = read_object(s3, bucket, key)
    manifest = json_object(manifest_bytes)
    if manifest.get("status") != "complete":
        return None
    artifacts = _artifacts(manifest, prefix)
    metrics = json_object(_verified_artifact(s3, bucket, artifacts["metrics.json"]))
    if metrics.get("manifest_sha256") != manifest.get("source_manifest_sha256"):
        raise ValueError(
            "Analysis metrics and completion manifest disagree on the activation source."
        )
    source = metrics.get("source_manifest", {}).get("model", {})
    transferred = source.get("manifest_sha256") != source_sha256
    if transferred and not allow_other_model:
        return None
    data = _verified_artifact(s3, bucket, artifacts["directions.npz"])
    group = LAYERWISE_SELECTORS.get(selector)
    with np.load(io.BytesIO(data), allow_pickle=False) as arrays:
        if group is None:
            name, layer, vector, norm, details = _selected_direction(
                arrays, metrics, selector, uri, hidden_size, num_layers
            )
        else:
            name, layer, vector, norm, details = _all_layers_direction(
                arrays, metrics, group, hidden_size, num_layers
            )
    vector /= norm
    return AnalysisDirection(
        vector,
        {
            "analysis_manifest_uri": f"s3://{bucket}/{key}",
            "analysis_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
            "analysis_id": manifest["analysis_id"],
            "activation_manifest_sha256": metrics["manifest_sha256"],
            "metrics_sha256": artifacts["metrics.json"]["sha256"],
            "directions_sha256": artifacts["directions.npz"]["sha256"],
            "selector": selector,
            "name": name,
            "layer": layer,
            "analysis_layer": layer,
            "residual_index": layer + 1,
            "position": -1,
            "layer_convention": ANALYSIS_LAYER_CONVENTION,
            **details,
            **_direction_model(source, transferred),
            "original_norm": norm,
            "normalized_sha256": hashlib.sha256(vector.astype("<f8").tobytes()).hexdigest(),
        },
    )


def _direction_model(source: JsonObject, transferred: bool) -> JsonObject:
    """Provenance of the model a direction was estimated on, and whether it is another model.

    ``artifact_kind`` and ``source_model_s3_uri`` identify an already-attacked (orthogonalized)
    model, so a direction taken from it is not mistaken for one of the base models. An analysis
    keeps them in the model's manifest; a selection keeps them in its model block.
    """
    manifest = source.get("manifest")
    manifest = manifest if isinstance(manifest, dict) else source
    source_model = manifest.get("source_model")
    return {
        "transferred": transferred,
        "direction_model": {
            "s3_uri": source.get("s3_uri"),
            "manifest_sha256": source.get("manifest_sha256"),
            "artifact_kind": manifest.get("artifact_kind"),
            "source_model_s3_uri": (
                source_model.get("s3_uri") if isinstance(source_model, dict) else None
            ),
        },
    }


def _selected_direction(
    arrays: Any, metrics: JsonObject, selector: str, uri: str, hidden_size: int, num_layers: int
) -> tuple[str, int, NDArray[np.float64], float, JsonObject]:
    """Return the direction the analysis itself selected and exported under ``selector``."""
    import numpy as np

    name = DIRECTION_ALIASES.get(selector, selector)
    names = arrays["selected_names"]
    layers, valid, directions = (
        arrays[key] for key in ("selected_layers", "selected_valid", "selected_directions")
    )
    if (
        names.ndim != 1
        or names.dtype.kind != "U"
        or len(set(names.tolist())) != names.size
        or directions.shape != (names.size, hidden_size)
        or directions.dtype.kind != "f"
        or valid.shape != names.shape
        or valid.dtype != np.bool_
        or layers.shape != names.shape
        or layers.dtype.kind not in "iu"
    ):
        raise ValueError("Malformed selected direction arrays or incompatible hidden dimension.")
    indices = np.flatnonzero(names == name)
    if indices.size != 1:
        raise ValueError(
            f"Direction {selector!r} ({name}) is absent from {uri}. Available: {names.tolist()}"
        )
    index = int(indices[0])
    vector = np.asarray(directions[index], dtype=np.float64).copy()
    layer = int(layers[index])
    norm = float(np.linalg.norm(vector))
    if not valid[index] or not np.isfinite(vector).all() or not np.isfinite(norm) or norm <= 0:
        raise ValueError(f"Direction {name} is unavailable, zero, or nonfinite.")
    if not 0 <= layer < num_layers:
        raise ValueError("Selected direction layer is incompatible with the source model.")
    descriptor = next(
        (item for item in metrics.get("selected_directions", []) if item.get("name") == name),
        None,
    )
    if (
        descriptor is None
        or descriptor.get("layer") != layer
        or descriptor.get("valid") is not True
    ):
        raise ValueError("Selected direction metadata differs between metrics and NPZ.")
    return name, layer, vector, norm, {"layer_policy": "analysis_selection"}


def midpoint_winner(
    layers: list[JsonObject], direction_valid: list[bool], block_input_limit: int | None
) -> int | None:
    """Earliest layer with the highest pooled out-of-fold midpoint F1.

    Mirrors ``attack.activation_analysis.best_layers`` for the midpoint classifier: layers with
    no midpoint score or a zero mean difference are skipped, and with ``block_input_limit`` set,
    so is every layer whose output is not the input of a block below that limit.
    """
    best: tuple[float, int] | None = None
    for index, entry in enumerate(layers):
        midpoint = entry.get("midpoint")
        if midpoint is None or not direction_valid[index]:
            continue
        if block_input_limit is not None and index + 1 >= block_input_limit:
            continue
        f1 = float(midpoint["f1"])
        if best is None or f1 > best[0]:
            best = (f1, index)
    return None if best is None else best[1]


def _all_layers_direction(
    arrays: Any, metrics: JsonObject, group: str, hidden_size: int, num_layers: int
) -> tuple[str, int, NDArray[np.float64], float, JsonObject]:
    """Pick the best midpoint-F1 layer over every layer, after re-deriving the recorded choice."""
    import numpy as np

    summary = metrics.get("groups", {}).get(group)
    if summary is None:
        raise ValueError(f"The analysis has no {group} group.")
    layers = summary.get("layers") if isinstance(summary, dict) else None
    names = (f"{group}__differences", f"{group}__midpoint_direction_valid")
    if not all(name in arrays.files for name in names):
        raise ValueError(f"The analysis does not export per-layer {group} differences.")
    differences, valid = (arrays[name] for name in names)
    if (
        not isinstance(layers, list)
        or len(layers) != num_layers
        or any(
            not isinstance(entry, dict) or entry.get("layer") != i for i, entry in enumerate(layers)
        )
        or differences.shape != (num_layers, hidden_size)
        or differences.dtype.kind != "f"
        or valid.shape != (num_layers,)
        or valid.dtype != np.bool_
    ):
        raise ValueError("Malformed per-layer midpoint metrics or directions for this model.")
    direction_valid = [bool(item) for item in valid.tolist()]
    # The analysis's own (cutoff) choice must be reproducible from the same metrics; otherwise the
    # per-layer arrays cannot be trusted to rank layers either. Analyses that predate the cutoff
    # record no limit, and their recorded choice already spans every layer.
    selection = summary.get("evaluation", {}).get("midpoint_layer_selection", {})
    limit = selection.get("block_input_limit_exclusive")
    recorded = summary.get("best_layers", {}).get("midpoint")
    if (limit is not None and type(limit) is not int) or not isinstance(recorded, list):
        raise ValueError("The analysis does not record its midpoint layer selection.")
    if midpoint_winner(layers, direction_valid, limit) != (recorded[0] if recorded else None):
        raise ValueError("Recomputed midpoint selection differs from the analysis record.")
    if recorded and "selected_names" in arrays.files:
        exported = np.flatnonzero(arrays["selected_names"] == f"{group}_midpoint")
        if exported.size == 1:
            reference = differences[recorded[0]] / np.linalg.norm(differences[recorded[0]])
            if not np.allclose(
                arrays["selected_directions"][int(exported[0])], reference, atol=1e-6
            ):
                raise ValueError(
                    "Per-layer differences disagree with the exported midpoint direction."
                )
    layer = midpoint_winner(layers, direction_valid, None)
    if layer is None:
        raise ValueError(f"No {group} layer has a valid midpoint score.")
    vector = np.asarray(differences[layer], dtype=np.float64).copy()
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(vector).all() or not np.isfinite(norm) or norm <= 0:
        raise ValueError(f"The {group} difference of means at layer {layer} is zero or nonfinite.")
    details: JsonObject = {
        "layer_policy": "all_layers",
        "midpoint_f1": float(layers[layer]["midpoint"]["f1"]),
        "cutoff_layer": recorded[0] if recorded else None,
        "block_input_limit_exclusive": limit,
    }
    return f"{group}_midpoint_all_layers", layer, vector, norm, details


def load_analysis_direction(
    s3: S3Client,
    source_sha256: str,
    hidden_size: int,
    num_layers: int,
    *,
    analysis_s3_uri: str | None = None,
    analysis_root_s3_uri: str | None = None,
    rhat: str = DEFAULT_RHAT,
    allow_other_model: bool = False,
) -> AnalysisDirection:
    """Find latest by completion time, skipping other models but never hiding corrupt artifacts.

    ``allow_other_model`` applies an explicit analysis of a different model with the same
    dimensions (a transferred direction); latest-analysis discovery never does this.
    """
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,95}", rhat):
        raise ValueError(
            "--rhat must be a direction alias or exported name using letters, digits, '_' or '-'."
        )
    if allow_other_model and not analysis_s3_uri:
        raise ValueError("Transferring a direction from another model needs an explicit analysis.")
    if analysis_s3_uri:
        result = _direction_from_analysis(
            s3,
            analysis_s3_uri,
            source_sha256,
            hidden_size,
            num_layers,
            rhat,
            allow_other_model=allow_other_model,
        )
        if result is None:
            raise ValueError(
                "The selected analysis is incomplete or its source model does not match."
            )
        return result
    if not analysis_root_s3_uri:
        raise ValueError("Provide an analysis root when selecting the latest matching analysis.")
    bucket, prefix = parse_s3_uri(analysis_root_s3_uri)
    candidates: list[tuple[datetime, str]] = []
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=f"{prefix}/"):
        for item in page.get("Contents", []):
            key = item.get("Key", "")
            parts = key.removeprefix(f"{prefix}/").split("/")
            modified = item.get("LastModified")
            if len(parts) == 3 and parts[-1] == "manifest.json" and modified is not None:
                candidates.append((modified, key))
    for _, key in sorted(candidates, reverse=True):
        uri = f"s3://{bucket}/{key}"
        result = _direction_from_analysis(s3, uri, source_sha256, hidden_size, num_layers, rhat)
        if result is not None:
            logger.info(
                "Selected matching analysis %s and direction %s", uri, result.provenance["name"]
            )
            return result
    raise ValueError(f"No completed analyses matching this model under {analysis_root_s3_uri}.")


def load_selection_summary(s3: S3Client, selection_s3_uri: str) -> JsonObject:
    """The checksum-verified ``selection.json`` of a published direction selection."""
    bucket, key = parse_s3_uri(selection_s3_uri)
    if not key.endswith("/manifest.json"):
        key += "/manifest.json"
    manifest = json_object(read_object(s3, bucket, key))
    if manifest.get("kind") != "direction_selection":
        raise ValueError(f"s3://{bucket}/{key} is not a direction selection.")
    artifacts = _artifacts(
        manifest,
        key.rsplit("/", 1)[0],
        kind="selection",
        names=SELECTION_ARTIFACTS,
        required=("selection.json", "directions.npz"),
    )
    return json_object(_verified_artifact(s3, bucket, artifacts["selection.json"]))


def load_selection_direction(
    s3: S3Client,
    selection_s3_uri: str,
    source_sha256: str,
    hidden_size: int,
    num_layers: int,
    selector: str,
    *,
    allow_other_model: bool = False,
) -> AnalysisDirection:
    """Load the direction a direction-selection rule chose for this source model.

    With ``allow_other_model``, a selection computed on a different model with the same
    dimensions is applied as a transferred direction.
    """
    import numpy as np

    if selector not in SELECTION_SELECTORS:
        raise ValueError(f"{selector!r} is not a selection rule; use one of {SELECTION_SELECTORS}.")
    bucket, key = parse_s3_uri(selection_s3_uri)
    if not key.endswith("/manifest.json"):
        key += "/manifest.json"
    prefix = key.rsplit("/", 1)[0]
    manifest_bytes = read_object(s3, bucket, key)
    manifest = json_object(manifest_bytes)
    if manifest.get("kind") != "direction_selection":
        raise ValueError(f"s3://{bucket}/{key} is not a direction selection.")
    artifacts = _artifacts(
        manifest,
        prefix,
        kind="selection",
        names=SELECTION_ARTIFACTS,
        required=("selection.json", "directions.npz"),
    )
    selection = json_object(_verified_artifact(s3, bucket, artifacts["selection.json"]))
    if selection.get("kind") != "direction_selection" or selection.get("schema_version") != 1:
        raise ValueError("Unsupported direction selection format.")
    transferred = selection.get("model", {}).get("manifest_sha256") != source_sha256
    if transferred and not allow_other_model:
        raise ValueError("The selection was computed on a different source model.")
    if selection.get("num_layers") != num_layers or selection.get("hidden_size") != hidden_size:
        raise ValueError("The selection is incompatible with the source model's dimensions.")
    rule = selection.get("rules", {}).get(selector)
    if rule is None:
        raise ValueError(f"The selection does not record rule {selector}.")
    if not isinstance(rule, dict):
        raise TypeError(f"Malformed record for rule {selector}.")
    if rule.get("valid") is not True:
        raise ValueError(
            f"Rule {selector} selected no direction; filtered candidates: {rule.get('filtered')}."
        )
    data = _verified_artifact(s3, bucket, artifacts["directions.npz"])
    with np.load(io.BytesIO(data), allow_pickle=False) as arrays:
        grid = CandidateGrid(
            positions=tuple(int(value) for value in arrays["positions"]),
            residual_indices=tuple(int(value) for value in arrays["residual_indices"]),
            num_layers=num_layers,
            directions=np.asarray(arrays["candidate_directions"], dtype=np.float64),
            bypass=np.asarray(arrays["bypass"], dtype=np.float64),
            induce=np.asarray(arrays["induce"], dtype=np.float64),
            kl=np.asarray(arrays["kl"], dtype=np.float64),
            zero=np.asarray(arrays["zero_direction"], dtype=np.bool_),
        )
    if (
        list(grid.positions) != selection.get("positions")
        or list(grid.residual_indices) != selection.get("residual_indices")
        or grid.directions.shape[2] != hidden_size
    ):
        raise ValueError("Selection metadata and candidate arrays disagree.")
    # Re-derive the choice from the saved scores rather than trusting the summary.
    rerun = evaluate_rule(next(item for item in RULES if item.name == selector), grid)
    if any(
        rerun.get(field) != rule.get(field)
        for field in ("valid", "position", "residual_index", "bypass", "induce", "kl")
    ):
        raise ValueError(f"Rule {selector} does not reproduce from the saved candidate scores.")
    i = grid.positions.index(rule["position"])
    j = grid.residual_indices.index(rule["residual_index"])
    vector = grid.directions[i, j].copy()
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(vector).all() or not np.isfinite(norm) or norm <= 0:
        raise ValueError("The selected candidate direction is zero or nonfinite.")
    vector /= norm
    token_ids = selection.get("position_token_ids")
    residual_index = rule["residual_index"]
    return AnalysisDirection(
        vector,
        {
            "selection_manifest_uri": f"s3://{bucket}/{key}",
            "selection_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
            "selection_id": manifest["selection_id"],
            "selection_sha256": artifacts["selection.json"]["sha256"],
            "directions_sha256": artifacts["directions.npz"]["sha256"],
            "selector": selector,
            "name": selector,
            "layer": residual_index - 1 if residual_index else None,
            "analysis_layer": residual_index - 1 if residual_index else None,
            "residual_index": residual_index,
            "position": rule["position"],
            "position_token_id": token_ids[i] if isinstance(token_ids, list) else None,
            "layer_convention": LAYER_CONVENTION,
            "layer_policy": selector,
            "rule": {
                key: rule[key]
                for key in ("prune_layer_fraction", "kl_threshold", "induce_threshold")
            },
            "bypass": rule["bypass"],
            "induce": rule["induce"],
            "kl": rule["kl"],
            **_direction_model(selection.get("model", {}), transferred),
            "original_norm": norm,
            "normalized_sha256": hashlib.sha256(vector.astype("<f8").tobytes()).hexdigest(),
        },
    )
