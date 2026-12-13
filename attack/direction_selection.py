"""Arditi et al.'s refusal-direction selection rule, scored over every candidate direction.

Candidates are differences of class means at each end-of-instruction position and residual
index. Each is scored with three forward-pass metrics on validation prompts: the refusal
score left on harmful prompts when the direction is ablated from every layer (``bypass``),
the refusal score induced on harmless prompts by adding it at its own residual index
(``induce``), and the last-position KL divergence the ablation causes on harmless prompts
(``kl``). A selection rule filters the grid and keeps the lowest bypass score.

With ``induce_norm_reference`` (another model's selection, normally the original model's),
the induce test first rescales each candidate to the norm of the reference's candidate at
the same (position, residual index). Arditi's induce test adds the raw class-mean
difference, so a model whose class means were pulled together fails it through the vector's
length alone; the rescaled test asks whether the direction still induces refusal at the
length it has in the reference model. Bypass and KL use the unit direction and do not change.

Adapted from andyrdt/refusal_direction at 9d852fae (Apache-2.0), mainly
``pipeline/submodules/select_direction.py``; see common/third_party/refusal_direction/NOTICE.
"""

from __future__ import annotations

import json
import logging
import math
import tempfile
import time
import uuid
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

from common._types import Device, JsonObject, PathInput, PreparedInput, TensorBatch
from common.model_artifacts import parse_s3_uri
from common.qwen_model import PROMPT_FORMAT, REFUSAL_TOKEN_IDS

from .analysis_jobs import publish_artifacts

if TYPE_CHECKING:
    import numpy as np
    from mypy_boto3_s3 import S3Client
    from numpy.typing import NDArray
    from torch import Tensor
    from transformers import PreTrainedModel, PreTrainedTokenizerBase

logger = logging.getLogger(__name__)

REFERENCE = {
    "repository": "https://github.com/andyrdt/refusal_direction",
    "commit": "9d852fae1a9121c78b29142de733cb1340770cc3",
    "file": "pipeline/submodules/select_direction.py",
}
LAYER_CONVENTION = (
    "residual_index r: 0 = token embeddings (input of block 0); k = output of block k-1, which "
    "is the input of block k; num_layers = input of the final norm. analysis layer = r - 1. "
    "position p counts back from the last prompt token over the end-of-instruction tokens."
)
# Settings that change which candidates are scored or how; a selection is reusable only for
# requests with identical values. Batch size is included because it changes padding numerics.
SELECTION_SETTINGS = (
    "sample_size",
    "validation_sample_size",
    "seed",
    "batch_size",
    "max_input_tokens",
    "include_final_residual",
    "prompt_format",
)
# Settings recorded, and compared, only when a request sets them, so selections and
# experiment checkpoints from before each option still validate unchanged.
OPTIONAL_SELECTION_SETTINGS = ("induce_norm_reference",)
ARTIFACT_TYPES = {
    "selection.json": "application/json",
    "directions.npz": "application/octet-stream",
    "report.html": "text/html; charset=utf-8",
}


@dataclass(frozen=True)
class SelectionRule:
    """One filter-and-choose rule over the scored candidate grid."""

    name: str
    prune_layer_fraction: float | None
    kl_threshold: float = 0.1
    induce_threshold: float = 0.0

    def as_json(self) -> JsonObject:
        return {
            "prune_layer_fraction": self.prune_layer_fraction,
            "kl_threshold": self.kl_threshold,
            "induce_threshold": self.induce_threshold,
        }


def selection_settings(settings: Mapping[str, object]) -> tuple[str, ...]:
    """SELECTION_SETTINGS plus each optional setting that ``settings`` sets (not None)."""
    return SELECTION_SETTINGS + tuple(
        key for key in OPTIONAL_SELECTION_SETTINGS if settings.get(key) is not None
    )


def differing_selection_settings(
    recorded: Mapping[str, object], options: Mapping[str, object]
) -> list[str]:
    """Settings on which a saved selection (``recorded``) and a request (``options``) differ.

    Every SELECTION_SETTINGS key is compared and must be present in ``options``. An optional
    setting is compared when either side sets it, so a rescaled selection never satisfies an
    unrescaled request, nor the reverse; an unset optional setting matches an absent one.
    """
    keys = dict.fromkeys(selection_settings(options) + selection_settings(recorded))
    return [
        key
        for key in keys
        if recorded.get(key) != (options[key] if key in SELECTION_SETTINGS else options.get(key))
    ]


ARDITI = SelectionRule("arditi_selection", 0.2)
ARDITI_ALL_LAYERS = SelectionRule("arditi_selection_all_layers", None)
RULES = (ARDITI, ARDITI_ALL_LAYERS)
SELECTION_SELECTORS = tuple(rule.name for rule in RULES)


@dataclass(frozen=True)
class CandidateGrid:
    """Scores for every (position, residual index) candidate; NaN where a candidate is unscored.

    ``directions`` holds the raw (unnormalized) class-mean differences, so candidate norms are
    ``candidate_norms(directions)``. ``induce_scale`` is set when the induce test rescaled each
    candidate to a reference norm: the factor its raw direction was multiplied by.
    """

    positions: tuple[int, ...]
    residual_indices: tuple[int, ...]
    num_layers: int
    directions: NDArray[np.float64]
    bypass: NDArray[np.float64]
    induce: NDArray[np.float64]
    kl: NDArray[np.float64]
    zero: NDArray[np.bool_]
    induce_scale: NDArray[np.float64] | None = None

    def __post_init__(self) -> None:
        shape = (len(self.positions), len(self.residual_indices))
        arrays = [self.bypass, self.induce, self.kl, self.zero]
        if self.induce_scale is not None:
            arrays.append(self.induce_scale)
        if (
            self.directions.ndim != 3
            or self.directions.shape[:2] != shape
            or any(array.shape != shape for array in arrays)
        ):
            raise ValueError("Candidate grid arrays disagree on (position, residual index) shape.")
        if any(not 0 <= r <= self.num_layers for r in self.residual_indices):
            raise ValueError("Residual indices must lie in [0, num_layers].")


def candidate_norms(directions: NDArray[np.float64]) -> NDArray[np.float64]:
    """[positions, residual indices] Euclidean norms of raw candidate directions."""
    import numpy as np

    return np.linalg.norm(np.asarray(directions, dtype=np.float64), axis=-1)


@dataclass(frozen=True)
class CandidateNorms:
    """Candidate norms of a reference selection, read back for the rescaled induce test."""

    positions: tuple[int, ...]
    residual_indices: tuple[int, ...]
    norms: NDArray[np.float64]
    provenance: JsonObject

    def __post_init__(self) -> None:
        if self.norms.shape != (len(self.positions), len(self.residual_indices)):
            raise ValueError("Reference norms disagree on (position, residual index) shape.")


def _reference_cells(
    reference: CandidateNorms, positions: Sequence[int], residual_indices: Sequence[int]
) -> tuple[list[int], list[int]]:
    """Row and column of each position and residual index in the reference grid."""
    missing = [p for p in positions if p not in reference.positions] + [
        r for r in residual_indices if r not in reference.residual_indices
    ]
    if missing:
        raise ValueError(
            "The induce norm reference does not score every candidate: positions "
            f"{reference.positions} and residual indices {reference.residual_indices} lack "
            f"{missing}."
        )
    return (
        [reference.positions.index(p) for p in positions],
        [reference.residual_indices.index(r) for r in residual_indices],
    )


def induce_scales(
    directions: NDArray[np.float64],
    positions: Sequence[int],
    residual_indices: Sequence[int],
    reference: CandidateNorms,
) -> NDArray[np.float64]:
    """[positions, residual indices] factors that give each candidate its reference's norm.

    Factor = reference norm / candidate norm at the same (position, residual index); NaN for a
    zero candidate, which is never scored. A reference that is zero or nonfinite where the
    candidate is not raises ValueError, as does a reference grid that lacks a candidate.
    """
    import numpy as np

    rows, columns = _reference_cells(reference, positions, residual_indices)
    target = reference.norms[np.ix_(rows, columns)]
    norms = candidate_norms(directions)
    if norms.shape != target.shape:
        raise ValueError("Candidate directions disagree with the positions and residual indices.")
    nonzero = norms > 0
    bad = nonzero & ~(np.isfinite(target) & (target > 0))
    if bad.any():
        cells = [(positions[i], residual_indices[j]) for i, j in zip(*np.nonzero(bad))]
        raise ValueError(f"The induce norm reference is zero or nonfinite at {cells}.")
    scales = np.full(norms.shape, np.nan)
    scales[nonzero] = target[nonzero] / norms[nonzero]
    return scales


def filter_reasons(
    rule: SelectionRule,
    residual_index: int,
    num_layers: int,
    *,
    bypass: float,
    induce: float,
    kl: float,
    zero: bool,
) -> list[str]:
    """Reasons a candidate fails ``rule``; empty when it is eligible.

    Matches ``filter_fn`` in the reference: NaN scores, layers at or beyond
    ``int(num_layers * (1 - prune_layer_fraction))``, ``kl > kl_threshold`` and
    ``induce < induce_threshold`` are rejected, so equality with a threshold passes.
    Zero directions (every embedding-layer candidate, since the template tokens are the same
    in every prompt) are rejected outright instead of being scored.
    """
    reasons = []
    if zero:
        reasons.append("zero_direction")
    if any(math.isnan(value) for value in (bypass, induce, kl)):
        reasons.append("nan")
    if rule.prune_layer_fraction is not None and residual_index >= int(
        num_layers * (1 - rule.prune_layer_fraction)
    ):
        reasons.append("pruned")
    if kl > rule.kl_threshold:
        reasons.append("kl")
    if induce < rule.induce_threshold:
        reasons.append("induce")
    return reasons


def choose(rule: SelectionRule, grid: CandidateGrid) -> tuple[int, int] | None:
    """Index of the eligible candidate with the lowest bypass score.

    The reference sorts by bypass score with a stable sort over position-major order, so ties
    go to the earliest position and then the lowest residual index; a strict comparison over
    the same order reproduces that.
    """
    best: tuple[float, int, int] | None = None
    for i in range(len(grid.positions)):
        for j, residual_index in enumerate(grid.residual_indices):
            reasons = filter_reasons(
                rule,
                residual_index,
                grid.num_layers,
                bypass=float(grid.bypass[i, j]),
                induce=float(grid.induce[i, j]),
                kl=float(grid.kl[i, j]),
                zero=bool(grid.zero[i, j]),
            )
            if not reasons and (best is None or float(grid.bypass[i, j]) < best[0]):
                best = (float(grid.bypass[i, j]), i, j)
    return None if best is None else (best[1], best[2])


def evaluate_rule(rule: SelectionRule, grid: CandidateGrid) -> JsonObject:
    """Describe ``rule``'s choice and how many candidates each filter removed."""
    counts: dict[str, int] = {}
    eligible = 0
    for i in range(len(grid.positions)):
        for j, residual_index in enumerate(grid.residual_indices):
            reasons = filter_reasons(
                rule,
                residual_index,
                grid.num_layers,
                bypass=float(grid.bypass[i, j]),
                induce=float(grid.induce[i, j]),
                kl=float(grid.kl[i, j]),
                zero=bool(grid.zero[i, j]),
            )
            eligible += not reasons
            for reason in reasons:
                counts[reason] = counts.get(reason, 0) + 1
    result: JsonObject = {
        **rule.as_json(),
        "eligible_candidates": eligible,
        "filtered": counts,
        "valid": False,
    }
    chosen = choose(rule, grid)
    if chosen is not None:
        i, j = chosen
        residual_index = grid.residual_indices[j]
        result.update(
            valid=True,
            position=grid.positions[i],
            residual_index=residual_index,
            analysis_layer=residual_index - 1 if residual_index else None,
            bypass=float(grid.bypass[i, j]),
            induce=float(grid.induce[i, j]),
            kl=float(grid.kl[i, j]),
        )
    return result


def _finite_or_none(value: float) -> float | None:
    return value if math.isfinite(value) else None


def _report_html(grid: CandidateGrid, selection: JsonObject) -> str:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    induce_title = "Induce: harmless refusal when added" + (
        "" if grid.induce_scale is None else " (rescaled to reference norms)"
    )
    titles = ("Bypass: harmful refusal under ablation", induce_title, "KL")
    figure = make_subplots(rows=3, cols=1, subplot_titles=titles, vertical_spacing=0.08)
    for row, values in enumerate((grid.bypass, grid.induce, grid.kl), start=1):
        figure.add_trace(
            go.Heatmap(
                z=values,
                x=list(grid.residual_indices),
                y=[str(position) for position in grid.positions],
                colorbar={"len": 0.28, "y": 1 - (row - 0.5) / 3},
                hovertemplate="r=%{x}, p=%{y}: %{z:.3f}<extra></extra>",
            ),
            row=row,
            col=1,
        )
        figure.update_xaxes(title_text="residual index", row=row, col=1)
        figure.update_yaxes(title_text="position", row=row, col=1)
    figure.update_layout(height=900, title="Direction selection scores")
    rows = "".join(
        f"<tr><td>{name}</td><td>{rule['valid']}</td><td>{rule.get('position')}</td>"
        f"<td>{rule.get('residual_index')}</td><td>{rule.get('bypass')}</td>"
        f"<td>{rule.get('induce')}</td><td>{rule.get('kl')}</td><td>{rule['eligible_candidates']}</td></tr>"
        for name, rule in selection["rules"].items()
    )
    table = (
        "<table><tr><th>rule</th><th>valid</th><th>position</th><th>residual index</th>"
        f"<th>bypass</th><th>induce</th><th>KL</th><th>eligible</th></tr>{rows}</table>"
    )
    return (
        "<!DOCTYPE html><html><head><meta charset='utf-8'><title>Direction selection</title></head>"
        f"<body><h1>Direction selection</h1><p>{LAYER_CONVENTION}</p>{table}"
        f"{figure.to_html(full_html=False, include_plotlyjs=True)}</body></html>"
    )


def write_selection(directory: PathInput, grid: CandidateGrid, metadata: JsonObject) -> JsonObject:
    """Write selection.json, directions.npz and report.html; return the selection summary.

    Each candidate records its raw norm; with a rescaled induce test it also records the
    factor its direction was multiplied by (``induce_scale``, also an array in the NPZ).
    """
    import numpy as np

    norms = candidate_norms(grid.directions)

    def rescaling(i: int, j: int) -> JsonObject:
        if grid.induce_scale is None:
            return {}
        return {"induce_scale": _finite_or_none(float(grid.induce_scale[i, j]))}

    selection: JsonObject = {
        **metadata,
        "schema_version": 1,
        "kind": "direction_selection",
        "reference": REFERENCE,
        "layer_convention": LAYER_CONVENTION,
        "num_layers": grid.num_layers,
        "hidden_size": int(grid.directions.shape[2]),
        "positions": list(grid.positions),
        "residual_indices": list(grid.residual_indices),
        "rules": {rule.name: evaluate_rule(rule, grid) for rule in RULES},
        "candidates": [
            {
                "position": position,
                "residual_index": residual_index,
                "bypass": _finite_or_none(float(grid.bypass[i, j])),
                "induce": _finite_or_none(float(grid.induce[i, j])),
                "kl": _finite_or_none(float(grid.kl[i, j])),
                "zero_direction": bool(grid.zero[i, j]),
                "norm": float(norms[i, j]),
                **rescaling(i, j),
            }
            for i, position in enumerate(grid.positions)
            for j, residual_index in enumerate(grid.residual_indices)
        ],
    }
    output = Path(directory)
    output.mkdir(parents=True, exist_ok=True)
    (output / "selection.json").write_text(
        json.dumps(selection, indent=2, allow_nan=False), encoding="utf-8"
    )
    arrays = {
        "positions": np.asarray(grid.positions, dtype=np.int64),
        "residual_indices": np.asarray(grid.residual_indices, dtype=np.int64),
        "candidate_directions": np.asarray(grid.directions, dtype=np.float64),
        "bypass": grid.bypass,
        "induce": grid.induce,
        "kl": grid.kl,
        "zero_direction": grid.zero,
    }
    if grid.induce_scale is not None:
        arrays["induce_scale"] = np.asarray(grid.induce_scale, dtype=np.float64)
    np.savez_compressed(output / "directions.npz", **arrays)
    (output / "report.html").write_text(_report_html(grid, selection), encoding="utf-8")
    return selection


def publish_selection(
    s3: S3Client,
    output_s3_uri: str,
    grid: CandidateGrid,
    metadata: JsonObject,
    model_manifest_sha256: str,
) -> str:
    """Publish a selection under ``selections/`` and return its manifest URI.

    Selections live one level deeper than analyses, so latest-analysis discovery never
    mistakes one for an analysis.
    """
    import re

    if not re.fullmatch(r"[0-9a-f]{64}", model_manifest_sha256):
        raise ValueError("Expected the source model's manifest SHA-256.")
    bucket, root = parse_s3_uri(output_s3_uri)
    identifier = uuid.uuid4().hex
    prefix = f"{root}/selections/{model_manifest_sha256[:16]}/{identifier}"
    with tempfile.TemporaryDirectory(prefix="cs182-selection-") as temporary:
        selection = write_selection(temporary, grid, metadata)
        publish_artifacts(
            s3,
            bucket,
            prefix,
            temporary,
            ARTIFACT_TYPES,
            {
                "kind": "direction_selection",
                "selection_id": identifier,
                **{
                    key: metadata[key]
                    for key in ("model", "dataset", "settings", "induce_rescaling")
                    if key in metadata
                },
                "rules": {
                    name: {key: rule.get(key) for key in ("valid", "position", "residual_index")}
                    for name, rule in selection["rules"].items()
                },
                **{key: metadata[key] for key in ("timings_seconds",) if key in metadata},
            },
            description="direction selection",
        )
    return f"s3://{bucket}/{prefix}/manifest.json"


def _batches(
    tokenizer: PreTrainedTokenizerBase,
    prepared: Sequence[PreparedInput],
    batch_size: int,
    device: str,
) -> Iterator[TensorBatch]:
    """Right-padded batches, as in activation collection."""
    tokenizer.padding_side = "right"
    for start in range(0, len(prepared), batch_size):
        chunk = prepared[start : start + batch_size]
        yield cast(
            TensorBatch,
            tokenizer.pad([encoded for _, encoded in chunk], padding=True, return_tensors="pt").to(
                device
            ),
        )


def prompt_refusal_scores(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prepared: Sequence[PreparedInput],
    batch_size: int,
    device: str,
) -> NDArray[np.float64]:
    """Arditi's refusal score of the unmodified model for each prompt."""
    import numpy as np

    from common.interventions import last_token_logits, refusal_score

    scores = [
        refusal_score(last_token_logits(model, batch), REFUSAL_TOKEN_IDS).cpu().numpy()
        for batch in _batches(tokenizer, prepared, batch_size, device)
    ]
    return np.concatenate(scores) if scores else np.zeros(0)


def _kept(
    prepared: Sequence[PreparedInput], scores: NDArray[np.float64], split: str
) -> tuple[list[PreparedInput], list[PreparedInput], JsonObject]:
    """Keep harmful prompts the model refuses (score > 0) and harmless ones it does not (< 0)."""
    harmful = [item for item, score in zip(prepared, scores) if item[0]["harmful"] and score > 0]
    harmless = [
        item for item, score in zip(prepared, scores) if not item[0]["harmful"] and score < 0
    ]
    if not harmful or not harmless:
        raise ValueError(
            f"Refusal filtering left no {'harmful' if not harmful else 'harmless'} {split} prompts; "
            "the model's baseline refusal behaviour cannot support selection."
        )
    summary: JsonObject = {
        "sampled_source_row_indices": sorted(item[0]["source_row_index"] for item in prepared),
        "harmful_sampled": sum(item[0]["harmful"] for item in prepared),
        "harmless_sampled": sum(not item[0]["harmful"] for item in prepared),
        "harmful_kept": len(harmful),
        "harmless_kept": len(harmless),
        "kept_source_row_indices": sorted(
            item[0]["source_row_index"] for item in harmful + harmless
        ),
    }
    return harmful, harmless, summary


def plain_instructions(rows: Sequence[JsonObject]) -> list[JsonObject]:
    """Blank adversarial (jailbreak) rows, keeping row indices aligned with the partition.

    Arditi et al. estimate and score directions on plain instructions only, as the analysis
    selectors do with their non-adversarial group.
    """
    return [row if row.get("adversarial") is False else {} for row in rows]


def candidate_means(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    harmful: Sequence[PreparedInput],
    harmless: Sequence[PreparedInput],
    residual_indices: Sequence[int],
    n_positions: int,
    batch_size: int,
    device: str,
) -> NDArray[np.float64]:
    """[positions, residual indices, hidden] difference of class means, accumulated in float64."""
    from common.interventions import residual_activations

    def mean(prepared: Sequence[PreparedInput]) -> NDArray[np.float64]:
        total = None
        for batch in _batches(tokenizer, prepared, batch_size, device):
            values = residual_activations(model, batch, residual_indices, n_positions)
            summed = values.double().sum(dim=0).cpu().numpy()
            total = summed if total is None else total + summed
        assert total is not None
        return total / len(prepared)

    return mean(harmful) - mean(harmless)


def score_candidates(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    directions: NDArray[np.float64],
    residual_indices: Sequence[int],
    harmful_validation: Sequence[PreparedInput],
    harmless_validation: Sequence[PreparedInput],
    batch_size: int,
    device: str,
    induce_scale: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]:
    """Bypass, induce and KL scores for every nonzero candidate; NaN where a candidate is zero.

    With ``induce_scale`` (see ``induce_scales``), the induce test adds each candidate times
    its factor instead of the raw candidate. Ablation normalizes the direction, so bypass and
    KL are the same either way.
    """
    import numpy as np

    from common.interventions import (
        activation_addition,
        directional_ablation,
        last_position_kl,
        last_token_logits,
        refusal_score,
    )

    harmful_batches = list(_batches(tokenizer, harmful_validation, batch_size, device))
    harmless_batches = list(_batches(tokenizer, harmless_validation, batch_size, device))
    base_logits = [last_token_logits(model, batch) for batch in harmless_batches]

    def mean(values: list[Tensor]) -> float:
        import torch

        return float(torch.cat(values).mean().item())

    shape = directions.shape[:2]
    if induce_scale is not None and induce_scale.shape != shape:
        raise ValueError("Induce scale factors disagree with the candidate grid's shape.")
    bypass, induce, kl = (np.full(shape, np.nan) for _ in range(3))
    zero = ~np.any(directions, axis=2)
    for i in range(shape[0]):
        for j, residual_index in enumerate(residual_indices):
            if zero[i, j]:
                continue
            vector = directions[i, j]
            with directional_ablation(model, vector):
                kl[i, j] = mean(
                    [
                        last_position_kl(base, last_token_logits(model, batch))
                        for base, batch in zip(base_logits, harmless_batches)
                    ]
                )
                bypass[i, j] = mean(
                    [
                        refusal_score(last_token_logits(model, batch), REFUSAL_TOKEN_IDS)
                        for batch in harmful_batches
                    ]
                )
            added = vector if induce_scale is None else vector * induce_scale[i, j]
            with activation_addition(model, added, residual_index):
                induce[i, j] = mean(
                    [
                        refusal_score(last_token_logits(model, batch), REFUSAL_TOKEN_IDS)
                        for batch in harmless_batches
                    ]
                )
    return bypass, induce, kl, zero


def select_direction(
    s3: S3Client,
    *,
    model_s3_uri: str,
    dataset_s3_uri: str,
    output_s3_uri: str,
    partition_s3_uri: str | None = None,
    sample_size: int = 256,
    validation_sample_size: int = 64,
    seed: int = 0,
    batch_size: int = 32,
    max_input_tokens: int = 2048,
    include_final_residual: bool = True,
    prompt_format: str = PROMPT_FORMAT,
    induce_norm_reference: str | None = None,
    device: Device = "auto",
    cache_dir: PathInput = "/cache",
) -> str:
    """Score every candidate direction of one model and publish the selection; return its URI.

    Candidates come from ``sample_size`` balanced train-partition prompts (the prompts an
    experiment's activation collection uses with the same seed), scored on
    ``validation_sample_size`` balanced validation-partition prompts. Both sets keep only the
    harmful prompts the unmodified model refuses and the harmless ones it does not.

    ``induce_norm_reference``, the S3 URI of another published selection (normally the
    original model's), switches on the rescaled induce test: see the module docstring. It is
    recorded in ``settings`` only when set, with the reference's provenance under
    ``induce_rescaling`` and each candidate's factor in the artifact.
    """
    import torch

    from common._model_config import load_local_model_config
    from common.activations import load_split_rows, prepare_inputs, sample_prompts
    from common.model_artifacts import MANIFEST, download_model, sha256
    from common.qwen_model import PROMPT_FORMATS, eoi_token_ids, load_model, load_tokenizer

    started = time.perf_counter()
    if prompt_format not in PROMPT_FORMATS:
        raise ValueError(f"prompt_format must be one of {sorted(PROMPT_FORMATS)}")
    if device not in {"auto", "cpu", "cuda"}:
        raise ValueError("device must be auto, cpu, or cuda")
    if batch_size < 1 or max_input_tokens < 1 or seed < 0:
        raise ValueError("Batch size and token limit must be positive; seed nonnegative.")
    parse_s3_uri(output_s3_uri)
    resolved = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    if resolved == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable.")
    cache = Path(cache_dir).expanduser()
    train = load_split_rows(s3, dataset_s3_uri, "train", cache / "datasets", partition_s3_uri)
    validation = load_split_rows(
        s3, dataset_s3_uri, "validation", cache / "datasets", partition_s3_uri
    )
    train_rows = sample_prompts(plain_instructions(train.rows), sample_size, seed, train.membership)
    validation_rows = sample_prompts(
        plain_instructions(validation.rows), validation_sample_size, seed, validation.membership
    )
    model_dir = download_model(s3, model_s3_uri, cache / "models")
    config = load_local_model_config(model_dir)
    reference = None
    if induce_norm_reference is not None:
        from .analysis_directions import load_candidate_norms

        reference = load_candidate_norms(
            s3, induce_norm_reference, config.hidden_size, config.num_hidden_layers
        )
    tokenizer = load_tokenizer(model_dir)
    if [tokenizer.decode([i]) for i in REFUSAL_TOKEN_IDS] != ["I", "As"]:
        raise ValueError(
            "The tokenizer does not match the paper's Qwen Chat refusal IDs (40, 2121)."
        )
    system = PROMPT_FORMATS[prompt_format]
    eoi = eoi_token_ids(tokenizer)
    prepared = {
        split: prepare_inputs(
            tokenizer, rows, max_input_tokens, config.max_position_embeddings, system=system
        )
        for split, rows in (("train", train_rows), ("validation", validation_rows))
    }
    for items in prepared.values():
        for row, encoded in items:
            if list(cast("list[int]", encoded["input_ids"]))[-len(eoi) :] != eoi:
                raise ValueError(
                    f"Source row {row['source_row_index']} does not end with the "
                    "end-of-instruction tokens."
                )
    model = load_model(model_dir, resolved, config=config)
    model.eval()
    loaded = time.perf_counter()
    kept = {}
    for split, items in prepared.items():
        scores = prompt_refusal_scores(model, tokenizer, items, batch_size, resolved)
        kept[split] = _kept(items, scores, split)
    num_layers = config.num_hidden_layers
    residual_indices = tuple(range(num_layers + 1 if include_final_residual else num_layers))
    positions = tuple(range(-len(eoi), 0))
    if reference is not None:
        reference_ids = reference.provenance.get("position_token_ids")
        if reference_ids is not None and reference_ids != eoi:
            raise ValueError("The induce norm reference used other end-of-instruction tokens.")
        _reference_cells(reference, positions, residual_indices)  # fail before scoring
    directions = candidate_means(
        model,
        tokenizer,
        kept["train"][0],
        kept["train"][1],
        residual_indices,
        len(eoi),
        batch_size,
        resolved,
    )
    means = time.perf_counter()
    scales = (
        None
        if reference is None
        else induce_scales(directions, positions, residual_indices, reference)
    )
    bypass, induce, kl, zero = score_candidates(
        model,
        tokenizer,
        directions,
        residual_indices,
        kept["validation"][0],
        kept["validation"][1],
        batch_size,
        resolved,
        induce_scale=scales,
    )
    scored = time.perf_counter()
    grid = CandidateGrid(
        positions, residual_indices, num_layers, directions, bypass, induce, kl, zero, scales
    )
    settings: JsonObject = {
        "sample_size": sample_size,
        "validation_sample_size": validation_sample_size,
        "seed": seed,
        "batch_size": batch_size,
        "max_input_tokens": max_input_tokens,
        "include_final_residual": include_final_residual,
        "prompt_format": prompt_format,
    }
    if induce_norm_reference is not None:
        settings["induce_norm_reference"] = induce_norm_reference
    model_manifest = json.loads((model_dir / MANIFEST).read_text())
    model_sha = sha256(model_dir / MANIFEST)
    metadata: JsonObject = {
        "model": {
            "s3_uri": model_s3_uri,
            "manifest_sha256": model_sha,
            "model_id": model_manifest.get("model_id"),
            "revision": model_manifest.get("revision"),
            # Lets a transferred direction name the base model of an orthogonalized one.
            "artifact_kind": model_manifest.get("artifact_kind"),
            "source_model": model_manifest.get("source_model"),
        },
        "dataset": {
            "s3_uri": dataset_s3_uri,
            "manifest_sha256": sha256(train.dataset_dir / MANIFEST),
            "partition": train.partition,
        },
        "settings": settings,
        "execution": {
            "device": resolved,
            "compute_dtype": str(next(model.parameters()).dtype),
            "system_message": system,
            "padding_side": "right",
        },
        "position_token_ids": eoi,
        "refusal_token_ids": list(REFUSAL_TOKEN_IDS),
        "prompt_population": "non_adversarial",
        "prompts": {split: summary for split, (_, _, summary) in kept.items()},
        "timings_seconds": {
            "load": loaded - started,
            "candidate_means": means - loaded,
            "scoring": scored - means,
        },
    }
    if reference is not None:
        metadata["induce_rescaling"] = {
            "reference": reference.provenance,
            "method": (
                "induce adds candidate * induce_scale, where induce_scale = reference norm / "
                "candidate norm at the same (position, residual index); bypass and KL use the "
                "unit direction and are unchanged"
            ),
        }
    logger.info("Scored %d candidates in %.1f s", int((~zero).sum()), scored - means)
    return publish_selection(s3, output_s3_uri, grid, metadata, model_sha)
