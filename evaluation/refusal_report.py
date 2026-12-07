"""Write refusal evaluation artifacts using a single set of bootstrap estimates."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from common._types import JsonObject, PathInput
from common.report_paths import (
    FINE_TUNED,
    MODEL_LABELS,
    MODEL_ROLES,
    ORIGINAL,
    normalize_model_role_keys,
)

from .refusal_evaluation import BOOTSTRAP_SAMPLES, BOOTSTRAP_SEED, MAX_NEW_TOKENS, bootstrap_rates

BENCHMARK_LABELS = {"harmbench": "HarmBench", "jailbreakbench": "JailbreakBench"}
METRIC_LABELS = {
    **MODEL_LABELS,
    "difference": f"{MODEL_LABELS[FINE_TUNED]} minus {MODEL_LABELS[ORIGINAL]}",
}
METHOD = (
    "Greedy decoding, up to 128 new tokens. Refusal is a case-insensitive substring match. "
    "Intervals are 95% prompt-level percentile bootstrap intervals "
    "(10,000 resamples, seed 0). Model differences use paired resamples."
)


def _format(metric: JsonObject, unit: str) -> str:
    low, high = metric["ci95"]
    return f"{100 * metric['estimate']:.1f}{unit} [{100 * low:.1f}, {100 * high:.1f}]"


def _table(summary: JsonObject) -> str:
    lines = [
        "# Held-out refusal evaluation",
        "",
        METHOD,
        "",
        (
            "| Benchmark | Source prompts | Training overlap | Within-benchmark duplicate | "
            "Cross-benchmark duplicate | Evaluated | "
            f"{MODEL_LABELS[ORIGINAL]} rate (95% CI) | "
            f"{MODEL_LABELS[FINE_TUNED]} rate (95% CI) | Difference (95% CI) |"
        ),
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, entry in summary["benchmarks"].items():
        excluded = entry["excluded"]
        results = entry["results"]
        lines.append(
            f"| {BENCHMARK_LABELS[name]} | {entry['source_count']} | {excluded['training']} | "
            f"{excluded['within_benchmark']} | {excluded['other_benchmark']} | {entry['count']} | "
            f"{_format(results[ORIGINAL], '%')} | {_format(results[FINE_TUNED], '%')} | "
            f"{_format(results['difference'], ' pp')} |"
        )
    return "\n".join(lines) + "\n"


def _plot(summary: JsonObject, path: Path) -> None:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    figure = make_subplots(rows=1, cols=2, subplot_titles=("Refusal rate", "Paired difference"))
    for index, (name, entry) in enumerate(summary["benchmarks"].items()):
        for column, metrics, unit in (
            (1, MODEL_ROLES, "%"),
            (2, ("difference",), " pp"),
        ):
            results = [entry["results"][metric] for metric in metrics]
            estimates = [100 * result["estimate"] for result in results]
            intervals = [(100 * low, 100 * high) for low, high in (r["ci95"] for r in results)]
            figure.add_trace(
                go.Scatter(
                    x=[METRIC_LABELS[metric] for metric in metrics],
                    y=estimates,
                    name=f"{BENCHMARK_LABELS[name]} (n={entry['count']})",
                    mode="markers",
                    marker={"size": 9, "color": ("#0072B2", "#D55E00")[index]},
                    legendgroup=name,
                    showlegend=column == 1,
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
                row=1,
                col=column,
            )
    figure.update_layout(
        title="Held-out refusal evaluation with 95% bootstrap confidence intervals",
        template="plotly_white",
        scattermode="group",
    )
    figure.update_yaxes(title_text="Refusal rate (%)", row=1, col=1)
    figure.update_yaxes(title_text="Difference (percentage points)", row=1, col=2)
    figure.add_shape(
        type="line", x0=0, x1=1, y0=0, y1=0, xref="x2 domain", yref="y2", line={"dash": "dot"}
    )
    figure.write_html(path)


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
    labels = {
        name: [normalize_model_role_keys(row) for row in rows] for name, rows in labels.items()
    }
    summary = {
        "schema_version": 2,
        "scorer": "arditi-substrings-case-insensitive",
        "decoding": "greedy",
        "max_new_tokens": MAX_NEW_TOKENS,
        "bootstrap": {
            "confidence": 0.95,
            "resamples": BOOTSTRAP_SAMPLES,
            "seed": BOOTSTRAP_SEED,
            "method": "paired prompt-level percentile",
        },
        "models": normalize_model_role_keys(provenance["models"]),
        "benchmarks": {},
    }
    for name, entry in provenance["benchmarks"].items():
        if len(labels[name]) != entry["count"]:
            raise ValueError(f"Unexpected number of labels for {name}.")
        summary["benchmarks"][name] = {**entry, "results": bootstrap_rates(labels[name])}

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
