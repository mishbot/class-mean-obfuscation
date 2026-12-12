#!/usr/bin/env python3
"""Figure 3 on one layer and one projection: the original and fine-tuned models, before and after the attack.

Every panel shows the same analysis layer (zero-based block output, residual index layer + 1) of
the experiments' saved activation runs, projected onto the same two directions. With the default
`--basis shared`, both directions are fitted on the reference panel, the first experiment's model
before the attack (pass the original model's experiment first):

- horizontal: r, the normalized harmful-minus-harmless mean difference;
- vertical: PC1 of the reference panel's centered activations with r removed.

Each panel is centered at its own class-mean midpoint, and all panels share both axis ranges. The
horizontal distance between a panel's class centroids is then that model's mean difference along
the reference direction, and the panel title gives its class-mean gap (Eq. 5) at this layer.
`--basis own` fits r and PC1 on every panel separately (the v1 figure's convention, at one layer).
Writes PNG, HTML and two CSV files (points, and per-panel statistics).

Example:
  uv run --locked --extra analysis python infra/scripts/plot_shared_projection.py \\
      reports/activations/original-experiment-ID.json reports/activations/fine-tuned-experiment-ID.json \\
      --layer 10
"""

import argparse
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np

from attack.activation_analysis import class_mean_statistics, class_means, project_layer

STAGES = (("original", "before the attack"), ("orthogonalized", "after the attack"))


def fit_basis(features, labels):
    """(r, orthogonal PC1) of one panel, as the activation analysis defines them."""
    projection = project_layer(features, labels)
    return projection.direction, projection.orthogonal_pc1


def project_panels(panels, basis="shared"):
    """Coordinates and statistics for each panel, in order; the first panel is the reference.

    panels: list of (title, features [rows, hidden], harmful labels [rows], source row indices).
    """
    if basis not in {"shared", "own"}:
        raise ValueError("basis must be shared or own")
    if not panels:
        raise ValueError("Expected at least one panel.")
    reference = fit_basis(panels[0][1], panels[0][2])
    results = []
    for title, features, labels, rows in panels:
        features = np.asarray(features, dtype=np.float64)
        labels = np.asarray(labels, dtype=bool)
        direction, pc = reference if basis == "shared" else fit_basis(features, labels)
        harmful, harmless = class_means(features, labels)
        centered = features - (harmful + harmless) / 2
        coordinates = np.column_stack((centered @ direction, centered @ pc))
        statistics = class_mean_statistics(features, labels)
        results.append({
            "title": title,
            "coordinates": coordinates,
            "harmful": labels,
            "source_row_index": np.asarray(rows),
            "gap": statistics.gap,
            "separation": float((harmful - harmless) @ direction),
            "mean_norm": statistics.mean_norm,
        })
    return results


def projection_figure(results, *, layer, basis, columns=2):
    from plotly.subplots import make_subplots
    import plotly.graph_objects as go

    rows = -(-len(results) // columns)
    titles = [f"{result['title']} (gap {result['gap']:.2g})" if result["gap"] is not None else result["title"]
              for result in results]
    figure = make_subplots(rows=rows, cols=columns, subplot_titles=titles, shared_xaxes="all",
                           shared_yaxes="all", horizontal_spacing=0.06, vertical_spacing=0.1)
    for index, result in enumerate(results):
        row, col = index // columns + 1, index % columns + 1
        for harmful, label, color, symbol in ((True, "Harmful", "#dc2626", "triangle-up"),
                                              (False, "Harmless", "#2563eb", "circle")):
            selected = result["harmful"] == harmful
            figure.add_trace(go.Scatter(x=result["coordinates"][selected, 0], y=result["coordinates"][selected, 1],
                                        name=label, legendgroup=label, showlegend=index == 0, mode="markers",
                                        marker={"color": color, "symbol": symbol, "size": 6, "opacity": 0.6}),
                             row=row, col=col)
        figure.add_vline(x=0, line_dash="dash", line_color="gray", row=row, col=col)
    which = "the reference panel's" if basis == "shared" else "each panel's own"
    for col in range(1, columns + 1):
        figure.update_xaxes(title_text=f"(h − class-mean midpoint) · r ({which})", row=rows, col=col)
    for row in range(1, rows + 1):
        figure.update_yaxes(title_text=f"(h − midpoint) · PC1 ({which})", row=row, col=1)
    figure.update_layout(
        template="plotly_white", width=1100, height=460 * rows + 120, legend={"orientation": "h", "y": -0.08},
        title=f"Harmful and harmless activations at layer {layer} (residual index {layer + 1}), "
              f"{'shared' if basis == 'shared' else 'per-panel'} projection",
    )
    return figure


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiments", nargs="+", type=Path,
                        help="Experiment checkpoint JSON files; the first one's pre-attack panel is the reference")
    parser.add_argument("--layer", type=int, required=True,
                        help="Analysis layer: zero-based decoder block output (residual index layer + 1)")
    parser.add_argument("--basis", choices=("shared", "own"), default="shared")
    parser.add_argument("--label", action="append", default=[],
                        help="Model name for each experiment, in order (default: the model role)")
    parser.add_argument("--group", choices=("non_adversarial", "adversarial"), default="non_adversarial")
    parser.add_argument("--output-dir", type=Path, default=Path("report_v2/images/shared-projection"))
    args = parser.parse_args()
    if args.label and len(args.label) != len(args.experiments):
        parser.error("Pass one --label per experiment, or none")
    try:
        import boto3
        from kaleido import write_fig_from_object_sync

        from attack.activation_runs import load_activation_run
        from common.report_paths import MODEL_LABELS, model_role

        panels = []
        for index, path in enumerate(args.experiments):
            experiment = json.loads(path.expanduser().read_text(encoding="utf-8"))
            s3 = boto3.Session(region_name=experiment.get("region") or os.environ.get("AWS_REGION")).client("s3")
            model = args.label[index] if args.label else MODEL_LABELS[model_role(experiment["original_model"])]
            for stage, when in STAGES:
                if not experiment.get(f"{stage}_activations"):
                    raise ValueError(f"{path} has no {stage}_activations; the experiment is incomplete.")
                run = load_activation_run(s3, experiment[f"{stage}_activations"])
                if not 0 <= args.layer < run.activations.shape[1]:
                    raise ValueError(f"Layer {args.layer} is outside 0..{run.activations.shape[1] - 1}.")
                mask = run.adversarial if args.group == "adversarial" else ~run.adversarial
                panels.append((f"{model}, {when}", run.activations[mask, args.layer, :], run.harmful[mask],
                               run.source_row_indices[mask]))
        results = project_panels(panels, args.basis)
        figure = projection_figure(results, layer=args.layer, basis=args.basis)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        stem = args.output_dir / f"shared-projection-layer{args.layer}-{args.basis}"
        with stem.with_suffix(".csv").open("w", newline="", encoding="utf-8") as output:
            writer = csv.writer(output)
            writer.writerow(["panel", "source_row_index", "harmful", "x", "y"])
            for result in results:
                for row, harmful, (x, y) in zip(result["source_row_index"], result["harmful"], result["coordinates"]):
                    writer.writerow([result["title"], int(row), bool(harmful), float(x), float(y)])
        statistics = stem.with_name(stem.name + "-panels.csv")
        with statistics.open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=["panel", "gap", "separation", "mean_norm"])
            writer.writeheader()
            writer.writerows({key: result[key] if key != "panel" else result["title"]
                              for key in ("panel", "gap", "separation", "mean_norm")} for result in results)
        stem.with_suffix(".html").write_text(figure.to_html(include_plotlyjs="cdn"), encoding="utf-8")
        write_fig_from_object_sync([{"fig": figure, "path": stem.with_suffix(".png"),
                                     "opts": {"format": "png", "scale": 2}}], kopts={"mathjax": False})
        for output_path in (stem.with_suffix(".png"), stem.with_suffix(".html"), stem.with_suffix(".csv"), statistics):
            print(output_path)
    except Exception as error:
        print(f"Shared-projection plot failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
