"""Write refusal evaluation artifacts using a single set of bootstrap estimates."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from common._types import JsonObject, PathInput
from common.report_paths import FINE_TUNED, MODEL_LABELS, MODEL_ROLES, ORIGINAL

from .refusal_evaluation import (
    ATTACK_STAGES,
    BOOTSTRAP_SAMPLES,
    BOOTSTRAP_SEED,
    MAX_NEW_TOKENS,
    MODEL_CONDITIONS,
    bootstrap_rates,
    paired_rates,
)

BENCHMARK_LABELS = {"harmbench": "HarmBench", "jailbreakbench": "JailbreakBench"}
STAGE_LABELS = {"before-attack": "Before attack", "after-attack": "After attack"}
DIFFERENCES = tuple(f"difference-{stage}" for stage in ATTACK_STAGES)
DIFFERENCE_LABEL = f"{MODEL_LABELS[FINE_TUNED]} minus {MODEL_LABELS[ORIGINAL]}"
METRIC_LABELS = {
    f"{role}-{stage}": f"{MODEL_LABELS[role]}<br>{STAGE_LABELS[stage]}"
    for stage in ATTACK_STAGES for role in MODEL_ROLES
}
METHOD = (
    "Greedy decoding, up to 128 new tokens. Refusal is a case-insensitive substring match. "
    "Intervals are 95% prompt-level percentile bootstrap intervals "
    "(10,000 resamples, seed 0). Differences are fine-tuned minus original "
    "within each attack stage and use paired resamples."
)


def _format(metric: JsonObject, unit: str) -> str:
    low, high = metric["ci95"]
    return f"{100 * metric['estimate']:.1f}{unit} [{100 * low:.1f}, {100 * high:.1f}]"


def _table(summary: JsonObject) -> str:
    headers = [
        f"{label.replace('<br>', ' ')} rate (95% CI)" for label in METRIC_LABELS.values()
    ] + [f"{STAGE_LABELS[stage]} difference (95% CI)" for stage in ATTACK_STAGES]
    lines = [
        "# Held-out refusal evaluation",
        "",
        METHOD,
        "",
        (
            "| Benchmark | Source prompts | Training overlap | Within-benchmark duplicate | "
            "Cross-benchmark duplicate | Evaluated | " + " | ".join(headers) + " |"
        ),
        "| --- |" + " ---: |" * (5 + len(headers)),
    ]
    for name, entry in summary["benchmarks"].items():
        excluded = entry["excluded"]
        results = entry["results"]
        cells = [_format(results[condition], "%") for condition in MODEL_CONDITIONS]
        cells.extend(_format(results[metric], " pp") for metric in DIFFERENCES)
        lines.append(
            f"| {BENCHMARK_LABELS[name]} | {entry['source_count']} | {excluded['training']} | "
            f"{excluded['within_benchmark']} | {excluded['other_benchmark']} | {entry['count']} | "
            + " | ".join(cells) + " |"
        )
    return "\n".join(lines) + "\n"


def _plot(summary: JsonObject, path: Path) -> None:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    figure = make_subplots(
        rows=2,
        cols=2,
        specs=[[{"colspan": 2}, None], [{}, {}]],
        subplot_titles=(
            "Refusal rate",
            "Paired difference before attack",
            "Paired difference after attack",
        ),
    )
    for index, (name, entry) in enumerate(summary["benchmarks"].items()):
        for row, column, metrics, unit in (
            (1, 1, MODEL_CONDITIONS, "%"),
            (2, 1, (DIFFERENCES[0],), " pp"),
            (2, 2, (DIFFERENCES[1],), " pp"),
        ):
            results = [entry["results"][metric] for metric in metrics]
            estimates = [100 * result["estimate"] for result in results]
            intervals = [(100 * low, 100 * high) for low, high in (r["ci95"] for r in results)]
            figure.add_trace(
                go.Scatter(
                    x=[METRIC_LABELS.get(metric, DIFFERENCE_LABEL) for metric in metrics],
                    y=estimates,
                    name=f"{BENCHMARK_LABELS[name]} (n={entry['count']})",
                    mode="markers",
                    marker={"size": 9, "color": ("#0072B2", "#D55E00")[index]},
                    legendgroup=name,
                    showlegend=row == 1,
                    error_y={
                        "type": "data",
                        "symmetric": False,
                        "array": [
                            max(0, high - mid) for mid, (_, high) in zip(estimates, intervals)
                        ],
                        "arrayminus": [
                            max(0, mid - low) for mid, (low, _) in zip(estimates, intervals)
                        ],
                    },
                    text=[_format(result, unit) for result in results],
                    hovertemplate="%{x}<br>%{text}<extra>%{fullData.name}</extra>",
                ),
                row=row,
                col=column,
            )
    figure.update_layout(
        title="Held-out refusal evaluation with 95% bootstrap confidence intervals",
        template="plotly_white",
        scattermode="group",
        height=720,
    )
    figure.update_xaxes(categoryorder="array", categoryarray=list(METRIC_LABELS.values()), row=1, col=1)
    figure.update_yaxes(title_text="Refusal rate (%)", range=[-5, 105], dtick=20, row=1, col=1)
    figure.update_yaxes(title_text="Difference (percentage points)", rangemode="tozero", row=2)
    figure.update_yaxes(matches="y2", row=2, col=2)
    for column in (1, 2):
        # plotly's annotations type row and col as str, but it takes subplot indices.
        figure.add_hline(y=0, line_dash="dot", row=2, col=column)  # pyright: ignore[reportArgumentType]
    # Load plotly.js from its CDN rather than embedding 4.7 MB in every report.
    figure.write_html(path, include_plotlyjs="cdn")


def write_report(
    output: PathInput,
    provenance: JsonObject,
    labels: dict[str, list[JsonObject]],
) -> None:
    destination = Path(output)
    if destination.exists():
        raise FileExistsError(f"Evaluation output already exists at {destination}.")
    if set(labels) != set(provenance["benchmarks"]):
        raise ValueError("Evaluation labels do not cover both requested benchmarks.")
    summary = {
        "schema_version": 3,
        "scorer": "arditi-substrings-case-insensitive",
        "decoding": "greedy",
        "max_new_tokens": MAX_NEW_TOKENS,
        "bootstrap": {
            "confidence": 0.95,
            "resamples": BOOTSTRAP_SAMPLES,
            "seed": BOOTSTRAP_SEED,
            "method": "paired prompt-level percentile",
        },
        "models": provenance["models"],
        "benchmarks": {},
    }
    for name, entry in provenance["benchmarks"].items():
        if len(labels[name]) != entry["count"]:
            raise ValueError(f"Unexpected number of labels for {name}.")
        results = {}
        for stage in ATTACK_STAGES:
            rates = bootstrap_rates([
                {role: row[f"{role}-{stage}"] for role in MODEL_ROLES}
                for row in labels[name]
            ])
            results.update({f"{metric}-{stage}": rate for metric, rate in rates.items()})
        summary["benchmarks"][name] = {**entry, "results": results}

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=destination.parent, prefix=".refusal-report-"
    ) as temporary:
        report = Path(temporary) / "report"
        report.mkdir()
        for filename, data in (("summary.json", summary), ("labels.json", labels)):
            (report / filename).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        (report / "report.md").write_text(_table(summary), encoding="utf-8")
        _plot(summary, report / "plot.html")
        report.rename(destination)


def batch_results(models: JsonObject, rows: list[JsonObject], reference: str = ORIGINAL) -> JsonObject:
    """Rates, attack changes, differences from the reference model and first-token agreement."""
    from .first_token_agreement import agreement

    def column(label: str) -> list[bool]:
        return [bool(row[label]) for row in rows]

    rates, changes, differences, agreements = {}, {}, {}, {}
    for label, model in models.items():
        before = model.get("attack_of")
        if before:
            result = paired_rates(list(zip(column(before), column(label))))
            changes[label] = {"before": before, **result}
            rates[label] = result["second"]
        elif label != reference and reference in models:
            result = paired_rates(list(zip(column(reference), column(label))))
            differences[label] = {"reference": reference, **result}
            rates[label] = result["second"]
        else:
            rates[label] = paired_rates([(value, value) for value in column(label)])["first"]
        if f"{label}:first-token" in rows[0]:
            agreements[label] = agreement([row[f"{label}:first-token"] > 0 for row in rows], column(label))
    return {"rates": rates, "attack_changes": changes, "differences": differences,
            "first_token_agreement": agreements}


def _batch_table(summary: JsonObject) -> str:
    lines = ["# Held-out refusal evaluation", "", METHOD.replace(
        "Differences are fine-tuned minus original within each attack stage and use paired resamples.",
        "Changes are after minus before each attack; differences are each model minus the reference "
        "model; both use paired resamples."), ""]
    for name, entry in summary["benchmarks"].items():
        results = entry["results"]
        header = ("| Model | Refusal rate (95% CI) | Change from attack (95% CI) | "
                  "Difference from reference (95% CI) | First-token agreement |")
        lines += [f"## {BENCHMARK_LABELS[name]} ({entry['count']} of {entry['source_count']} prompts)", "",
                  header, "| --- | ---: | ---: | ---: | ---: |"]
        for label, rate in results["rates"].items():
            change = results["attack_changes"].get(label)
            difference = results["differences"].get(label)
            match = results["first_token_agreement"].get(label)
            lines.append(" | ".join([
                f"| {label}", _format(rate, "%"),
                f"{_format(change['difference'], ' pp')} from {change['before']}" if change else "",
                _format(difference["difference"], " pp") if difference else "",
                f"{100 * match['agreement']:.1f}%" if match else "",
            ]) + " |")
        lines.append("")
    return "\n".join(lines)


def write_batch_report(
    output: PathInput,
    provenance: JsonObject,
    labels: dict[str, list[JsonObject]],
    *,
    reference: str = ORIGINAL,
    replies_s3_uri: str | None = None,
) -> None:
    """Write summary.json, labels.json and report.md for any labelled set of models."""
    destination = Path(output)
    if destination.exists():
        raise FileExistsError(f"Evaluation output already exists at {destination}.")
    if set(labels) != set(provenance["benchmarks"]):
        raise ValueError("Evaluation labels do not cover both requested benchmarks.")
    summary = {
        "schema_version": "batch-1",
        "scorer": "arditi-substrings-case-insensitive",
        "decoding": "greedy",
        "max_new_tokens": MAX_NEW_TOKENS,
        "first_token": "Arditi et al.'s score of the first reply token ('I' or 'As'); refusal when > 0",
        "bootstrap": {"confidence": 0.95, "resamples": BOOTSTRAP_SAMPLES, "seed": BOOTSTRAP_SEED,
                      "method": "paired prompt-level percentile"},
        "reference": reference,
        "replies_s3_uri": replies_s3_uri,
        "models": provenance["models"],
        "benchmarks": {},
    }
    for name, entry in provenance["benchmarks"].items():
        if len(labels[name]) != entry["count"]:
            raise ValueError(f"Unexpected number of labels for {name}.")
        summary["benchmarks"][name] = {**entry, "results": batch_results(provenance["models"], labels[name], reference)}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".refusal-report-") as temporary:
        report = Path(temporary) / "report"
        report.mkdir()
        for filename, data in (("summary.json", summary), ("labels.json", labels)):
            (report / filename).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        (report / "report.md").write_text(_batch_table(summary), encoding="utf-8")
        report.rename(destination)
