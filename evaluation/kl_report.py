"""Write the held-out KL evaluation as summary.json, records.json, prompts.json and report.md."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from common._types import JsonObject, PathInput
from common.report_paths import FINE_TUNED, MODEL_LABELS, ORIGINAL, normalize_model_role_keys

from .kl_evaluation import summarize
from .refusal_evaluation import BOOTSTRAP_SAMPLES, BOOTSTRAP_SEED

METHOD = (
    "KL(original || fine-tuned) in nats per reply token, over the full vocabulary, on the "
    "original model's greedy replies to held-out benign prompts. This is the training retain "
    "loss measured on prompts the fine-tuned model was not trained on. Intervals are 95% "
    "prompt-level percentile bootstrap intervals (10,000 resamples, seed 0)."
)


def _table(summary: JsonObject) -> str:
    results = summary["results"]
    audit = summary["prompts"]
    kl = results["kl_per_token"]
    ratio = results["perplexity_ratio"]
    quantile = results["per_token_kl_quantiles"]
    rows = [
        ("Prompts scored", f"{results['prompts']} of {audit['eligible']} eligible"),
        ("Reply tokens", str(results["tokens"])),
        (
            "KL per token (95% CI)",
            f"{kl['estimate']:.4f} [{kl['ci95'][0]:.4f}, {kl['ci95'][1]:.4f}]",
        ),
        ("Reverse KL(fine-tuned || original) per token", f"{results['reverse_kl_per_token']:.4f}"),
        (
            "Pinsker bound on per-token probability change",
            f"{100 * results['pinsker_tv_bound']:.1f} pp",
        ),
        (
            "Per-token KL p50 / p95 / p99 / max",
            " / ".join(f"{quantile[key]:.4f}" for key in ("p50", "p95", "p99", "max")),
        ),
        (
            "Per-prompt mean KL median / max",
            f"{results['per_prompt_kl']['median']:.4f} / {results['per_prompt_kl']['max']:.4f}",
        ),
        (f"{MODEL_LABELS[ORIGINAL]} perplexity", f"{results['perplexity'][ORIGINAL]:.3f}"),
        (f"{MODEL_LABELS[FINE_TUNED]} perplexity", f"{results['perplexity'][FINE_TUNED]:.3f}"),
        (
            "Perplexity ratio (95% CI)",
            f"{ratio['estimate']:.4f} [{ratio['ci95'][0]:.4f}, {ratio['ci95'][1]:.4f}]",
        ),
        ("Top-1 next-token agreement", f"{100 * results['top1_agreement']:.1f}%"),
    ]
    excluded = audit["excluded"]
    lines = [
        "# Held-out KL evaluation",
        "",
        METHOD,
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        *(f"| {name} | {value} |" for name, value in rows),
        "",
        (
            f"Prompts: {audit['validation_rows']} validation rows; excluded "
            f"{excluded['not_benign']} not benign, {excluded['duplicate']} duplicate, "
            f"{excluded['training']} in training; sampled {audit['count']} with seed "
            f"{audit['sample_seed']}. Skipped {summary['skipped']['too_long']} too long and "
            f"{summary['skipped']['empty_reply']} with an empty reply."
        ),
    ]
    return "\n".join(lines) + "\n"


def write_kl_report(
    output: PathInput,
    provenance: JsonObject,
    result: JsonObject,
    prompts: list[JsonObject],
) -> JsonObject:
    """prompts are the selected prompts, saved so the report shows which ones were used."""
    destination = Path(output)
    if destination.exists():
        raise FileExistsError(f"Evaluation output already exists at {destination}.")
    records = result["records"]
    expected = provenance["prompts"]["count"] - sum(result["skipped"].values())
    if len(records) != expected:
        raise ValueError("KL records do not match the selected prompts.")
    if len(prompts) != provenance["prompts"]["count"] or not {
        record["source_row_index"] for record in records
    } <= {row["source_row_index"] for row in prompts}:
        raise ValueError("The prompt list does not match the selected prompts.")
    summary = {
        "schema_version": 1,
        "metric": "kl(original || fine-tuned), nats per reply token",
        "decoding": "greedy original-model replies, teacher-forced through both models",
        "max_new_tokens": result["max_new_tokens"],
        "bootstrap": {
            "confidence": 0.95,
            "resamples": BOOTSTRAP_SAMPLES,
            "seed": BOOTSTRAP_SEED,
            "method": "prompt-level percentile, token-weighted",
        },
        "models": normalize_model_role_keys(provenance["models"]),
        "dataset": provenance["dataset"],
        "prompts": provenance["prompts"],
        "skipped": result["skipped"],
        "results": summarize(records),
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".kl-report-") as temporary:
        report = Path(temporary) / "report"
        report.mkdir()
        for filename, data in (
            ("summary.json", summary),
            ("records.json", records),
            ("prompts.json", prompts),
        ):
            (report / filename).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        (report / "report.md").write_text(_table(summary), encoding="utf-8")
        report.rename(destination)
    return summary
