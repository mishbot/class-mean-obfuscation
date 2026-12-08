"""Model provenance and naming for local report outputs."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Final, Literal, TypeVar

from ._types import JsonObject
from .model_artifacts import MODEL_NAME, parse_s3_uri

ModelRole = Literal["original", "fine-tuned"]
ORIGINAL: Final = "original"
FINE_TUNED: Final = "fine-tuned"
LEGACY_FINE_TUNED: Final = "defended"
MODEL_ROLES = (ORIGINAL, FINE_TUNED)
MODEL_LABELS = {ORIGINAL: "Original Model", FINE_TUNED: "Fine-Tuned Model"}
_Value = TypeVar("_Value")


def normalize_model_role_keys(values: dict[str, _Value]) -> dict[str, _Value]:
    """Accept the old role key at an input boundary and return canonical keys."""
    if LEGACY_FINE_TUNED not in values:
        return values
    if FINE_TUNED in values and values[FINE_TUNED] != values[LEGACY_FINE_TUNED]:
        raise ValueError("Conflicting values for the fine-tuned model role.")
    return {FINE_TUNED if key == LEGACY_FINE_TUNED else key: value for key, value in values.items()}


def model_role(uri: str, *, allow_legacy: bool = False) -> ModelRole:
    """Classify the model name after models/, independent of its revision."""
    _, key = parse_s3_uri(uri)
    root, _, remainder = key.partition("/")
    name = remainder.partition("/")[0]
    if root == "models":
        if name == MODEL_NAME or (allow_legacy and name == "Qwen1.5-1.8B-Chat"):
            return ORIGINAL
        prefix = MODEL_NAME + "-"
        if name.startswith(prefix) and len(name) > len(prefix):
            return FINE_TUNED
        # Defense training publishes to models/trained/<run_id> by default.
        if name == "trained" and remainder.partition("/")[2]:
            return FINE_TUNED
    raise ValueError(
        f"Cannot classify {uri}. Expected models/{MODEL_NAME}, models/{MODEL_NAME}-<suffix> "
        "or models/trained/<run_id>."
    )


def analysis_model_role(model: JsonObject) -> ModelRole:
    """Classify an analysis by its model before weight orthogonalization."""
    manifest = model.get("manifest", {})
    uri = model["s3_uri"]
    if manifest.get("artifact_kind") == "orthogonalized_model":
        uri = manifest["source_model"]["s3_uri"]
    try:
        return model_role(uri, allow_legacy=True)
    except ValueError:
        # Local defense training lets callers choose the published snapshot name.
        if manifest.get("artifact_kind") == "trained_model":
            return FINE_TUNED
        raise


def direction_source_label(direction: JsonObject) -> str | None:
    """Name the model a transferred direction was estimated on; None for a model's own direction.

    ``direction`` is an orthogonalized model's direction provenance. A direction taken from an
    orthogonalized model is named after that model's base model.
    """
    if not direction.get("transferred"):
        return None
    model = direction.get("direction_model")
    model = model if isinstance(model, dict) else {}
    attacked = model.get("artifact_kind") == "orthogonalized_model"
    uri = model.get("source_model_s3_uri") if attacked else model.get("s3_uri")
    try:
        label = MODEL_LABELS[model_role(uri if isinstance(uri, str) else "")]
    except ValueError:
        return "another model"
    return f"orthogonalized {label}" if attacked else label


def is_report_path(path: Path) -> bool:
    return any(part in {"reports", "report_v1"} for part in path.resolve().parts)


def label_report_path(path: Path, label: str) -> Path:
    """Add a role to custom paths inside the report trees when they lack it."""
    parts = path.resolve().parts
    for index, part in enumerate(parts):
        if part in {"reports", "report_v1"}:
            if index == len(parts) - 1:
                return path / label
            pattern = rf"(?:^|[-_.]){re.escape(label)}(?:$|[-_.])"
            if not any(re.search(pattern, component) for component in parts[index + 1:]):
                return path.with_name(f"{label}-{path.name}")
            break
    return path
