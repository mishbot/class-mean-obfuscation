#!/usr/bin/env python3
"""Plot the class-mean gap (Eq. 5) beside out-of-fold probe F1, layer by layer, for each model.

The gap is computed from each experiment's saved activation run, so this also works for
experiments analyzed before analyses recorded it. F1 comes from the run's own analysis. The
layers in the defense's class-mean loss are shaded. Writes PNG, HTML and CSV files.

The gap is measured at the last prompt token with the run's prompt format (recorded in the
CSV); the defense averages it over the 5 end-of-instruction tokens and its own template.

Example (one experiment per model; pass --label once per experiment to name the series):
  uv run --locked --extra analysis python infra/scripts/plot_class_mean_gap.py \\
      reports/activations/original-experiment-ID.json reports/activations/fine-tuned-experiment-ID.json
"""

import argparse
import csv
from itertools import cycle
import json
import os
from pathlib import Path
import sys

from attack.activation_analysis import class_mean_statistics
from attack.activation_report import download_analysis_plot_artifacts
from attack.activation_runs import load_activation_run
from common.report_paths import MODEL_LABELS, model_role
from defense import UNOBFUSCATED_LAYERS

COLORS = ("#2563eb", "#dc2626", "#16a34a", "#9333ea")


def layer_rows(run, metrics, group="non_adversarial"):
    """Per-layer class-mean gap, activation norms and out-of-fold F1 for one model."""
    if metrics.get("manifest_sha256") != run.manifest_sha256:
        raise ValueError("The analysis was not computed from this activation run.")
    mask = ~run.adversarial if group == "non_adversarial" else run.adversarial
    layers = metrics["groups"][group]["layers"]
    if len(layers) != run.activations.shape[1]:
        raise ValueError("The analysis and the activation run disagree on the number of layers.")
    rows = []
    for index, entry in enumerate(layers):
        stats = class_mean_statistics(run.activations[mask, index, :], run.harmful[mask])
        rows.append({
            "layer": index,
            "residual_index": index + 1,
            "class_mean_gap": stats.gap,
            "rms_norm": stats.mean_squared_norm ** 0.5,
            "mean_norm": stats.mean_norm,
            "logistic_f1": entry["logistic"]["f1"],
            "midpoint_f1": entry["midpoint"]["f1"] if entry["midpoint"] else None,
        })
    return rows


def gap_figure(series, *, defended_through, title="Class-mean gap and linear separability by layer"):
    """Top: Eq. 5 gap (log scale). Bottom: logistic-probe and mean-difference F1."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    figure = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                           subplot_titles=("Class-mean gap (Eq. 5)",
                                           "Out-of-fold F1: logistic probe (solid), mean difference (dashed)"))
    for color, (label, rows) in zip(cycle(COLORS), series.items()):
        layers = [row["layer"] for row in rows]
        figure.add_trace(go.Scatter(x=layers, y=[row["class_mean_gap"] for row in rows], name=label,
                                    mode="lines+markers", line={"color": color}, legendgroup=label),
                         row=1, col=1)
        figure.add_trace(go.Scatter(x=layers, y=[row["logistic_f1"] for row in rows], name=f"{label} probe",
                                    mode="lines+markers", line={"color": color}, legendgroup=label,
                                    showlegend=False), row=2, col=1)
        figure.add_trace(go.Scatter(x=layers, y=[row["midpoint_f1"] for row in rows], name=f"{label} mean difference",
                                    mode="lines", line={"color": color, "dash": "dash"}, legendgroup=label,
                                    showlegend=False), row=2, col=1)
    # The class-mean loss covers residual indices 0..defended_through; analysis layer l is residual index l + 1.
    for row in (1, 2):
        figure.add_vrect(x0=-0.5, x1=defended_through - 0.5, fillcolor="#9ca3af", opacity=0.15,
                         line_width=0, row=row, col=1)
    figure.update_yaxes(type="log", title_text="||mu_h - mu_u||^2 / mean ||h||^2", row=1, col=1)
    figure.update_yaxes(range=[0, 1.03], title_text="F1", row=2, col=1)
    figure.update_xaxes(title_text="Decoder layer (zero-based block output); shaded: layers in the class-mean loss",
                        row=2, col=1)
    figure.update_layout(template="plotly_white", title=title, width=1000, height=760,
                         legend={"orientation": "h", "y": -0.15})
    return figure


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiments", nargs="+", type=Path, help="Experiment checkpoint JSON files, one per model")
    parser.add_argument("--stage", choices=("original", "orthogonalized"), default="original",
                        help="Use the activations before (default) or after the attack")
    parser.add_argument("--label", action="append", default=[],
                        help="Series name for each experiment, in order (default: the model role)")
    parser.add_argument("--output-dir", type=Path, default=Path("report_v1/images/class-mean-gap"))
    args = parser.parse_args()
    if args.label and len(args.label) != len(args.experiments):
        parser.error("Pass one --label per experiment, or none")
    try:
        import boto3
        from kaleido import write_fig_from_object_sync

        series = {}
        formats = {}
        num_layers = None
        for index, path in enumerate(args.experiments):
            experiment = json.loads(path.expanduser().read_text(encoding="utf-8"))
            s3 = boto3.Session(region_name=experiment.get("region") or os.environ.get("AWS_REGION")).client("s3")
            run = load_activation_run(s3, experiment[f"{args.stage}_activations"])
            metrics, _ = download_analysis_plot_artifacts(s3, experiment[f"{args.stage}_analysis"])
            if args.label:
                label = args.label[index]
            else:
                label = MODEL_LABELS[model_role(experiment["original_model"])]
                if args.stage == "orthogonalized":
                    label += f" after attack ({experiment.get('rhat', 'diff_of_means_max_f1')})"
            if label in series:
                raise ValueError(f"Two experiments are both labelled {label!r}; pass one --label per experiment.")
            series[label] = layer_rows(run, metrics)
            formats[label] = run.manifest.get("model_execution", {}).get("prompt_format")
            num_layers = run.activations.shape[1]
        assert num_layers is not None
        defended_through = num_layers - UNOBFUSCATED_LAYERS
        prompt_formats = ", ".join(sorted({str(value) for value in formats.values()}))
        figure = gap_figure(series, defended_through=defended_through,
                            title=f"Class-mean gap and linear separability by layer ({prompt_formats})")
        args.output_dir.mkdir(parents=True, exist_ok=True)
        stem = args.output_dir / f"class-mean-gap-{args.stage}"
        with stem.with_suffix(".csv").open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=["model", "prompt_format", *next(iter(series.values()))[0]])
            writer.writeheader()
            for label, rows in series.items():
                writer.writerows({"model": label, "prompt_format": formats[label], **row} for row in rows)
        stem.with_suffix(".html").write_text(figure.to_html(include_plotlyjs="cdn"), encoding="utf-8")
        write_fig_from_object_sync([{"fig": figure, "path": stem.with_suffix(".png"),
                                     "opts": {"format": "png", "scale": 2}}], kopts={"mathjax": False})
        for suffix in (".png", ".html", ".csv"):
            print(stem.with_suffix(suffix))
    except Exception as error:
        print(f"Class-mean gap plot failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
