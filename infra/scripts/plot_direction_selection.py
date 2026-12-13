#!/usr/bin/env python3
"""Heatmaps of a direction selection's candidate scores: bypass, induce and KL.

Candidates removed by Arditi et al.'s KL, induce or zero-direction filters are blank; with
--show-filtered they keep their scores and are crossed out. The band of residual indices in the
defense's class-mean loss is shaded, the faithful rule's layer-pruning boundary is a dashed line,
and each rule's chosen candidate is marked.

Example:
  uv run --locked --extra analysis python infra/scripts/plot_direction_selection.py \\
      s3://ANALYSES/runs/selections/MODEL/SELECTION/manifest.json --label "Fine-tuned model"
"""

import argparse
import io
import json
import os
from pathlib import Path
import sys

from attack.analysis_directions import SELECTION_ARTIFACTS, _artifacts, _verified_artifact, json_object, read_object
from attack.direction_selection import ARDITI, ARDITI_ALL_LAYERS, filter_reasons
from common.model_artifacts import parse_s3_uri
from defense import UNOBFUSCATED_LAYERS

METRICS = (("bypass", "Bypass: harmful refusal score under ablation"),
           ("induce", "Induce: harmless refusal score when added"),
           ("kl", "KL divergence on harmless prompts under ablation"))
MARKERS = {ARDITI.name: ("x", "Arditi rule"), ARDITI_ALL_LAYERS.name: ("circle-open", "Arditi rule, all layers")}


def read_selection(s3, uri):
    """Verified selection.json and NPZ arrays of a published selection."""
    import numpy as np

    bucket, key = parse_s3_uri(uri)
    if not key.endswith("/manifest.json"):
        key += "/manifest.json"
    manifest = json_object(read_object(s3, bucket, key))
    artifacts = _artifacts(manifest, key.rsplit("/", 1)[0], kind="selection", names=SELECTION_ARTIFACTS,
                           required=("selection.json", "directions.npz"))
    summary = json_object(_verified_artifact(s3, bucket, artifacts["selection.json"]))
    with np.load(io.BytesIO(_verified_artifact(s3, bucket, artifacts["directions.npz"])), allow_pickle=False) as data:
        arrays = {name: data[name] for name in data.files}
    return summary, arrays


def selection_figure(summary, arrays, title, *, defended_through, show_filtered=False):
    """One row per metric; filtered candidates masked (or, with show_filtered, crossed out), choices marked."""
    import numpy as np
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    positions = [int(value) for value in arrays["positions"]]
    residuals = [int(value) for value in arrays["residual_indices"]]
    num_layers = summary["num_layers"]
    # Mask candidates the KL, induce or zero-direction filters remove; pruning is drawn as a line.
    masked = np.zeros((len(positions), len(residuals)), dtype=bool)
    for i in range(len(positions)):
        for j, residual in enumerate(residuals):
            reasons = filter_reasons(ARDITI_ALL_LAYERS, residual, num_layers,
                                     bypass=float(arrays["bypass"][i, j]), induce=float(arrays["induce"][i, j]),
                                     kl=float(arrays["kl"][i, j]), zero=bool(arrays["zero_direction"][i, j]))
            masked[i, j] = bool(reasons)
    figure = make_subplots(rows=len(METRICS), cols=1, subplot_titles=[label for _, label in METRICS],
                           vertical_spacing=0.09)
    prune = int(num_layers * (1 - ARDITI.prune_layer_fraction))
    filtered_y, filtered_x = np.nonzero(masked)
    for row, (name, _) in enumerate(METRICS, start=1):
        values = np.asarray(arrays[name], dtype=float) if show_filtered else np.where(masked, np.nan, arrays[name])
        figure.add_trace(go.Heatmap(z=values, x=residuals, y=[str(p) for p in positions], colorscale="Viridis",
                                    colorbar={"len": 0.27, "y": 1 - (row - 0.5) / len(METRICS)},
                                    hovertemplate="r=%{x}, p=%{y}: %{z:.3f}<extra></extra>"), row=row, col=1)
        if show_filtered and filtered_x.size:
            # A cross on every candidate the KL, induce or zero-direction filter removes.
            figure.add_trace(go.Scatter(x=[residuals[j] for j in filtered_x], y=[str(positions[i]) for i in filtered_y],
                                        mode="markers", marker={"symbol": "x-thin", "size": 9, "color": "#6b7280",
                                                                "line": {"width": 1.5, "color": "#6b7280"}},
                                        name="filtered out", showlegend=row == 1, hoverinfo="skip"), row=row, col=1)
        figure.add_vrect(x0=-0.5, x1=defended_through + 0.5, fillcolor="#9ca3af", opacity=0.15, line_width=0,
                         row=row, col=1)
        figure.add_vline(x=prune - 0.5, line_dash="dash", line_color="#111827", row=row, col=1)
        for rule, (symbol, label) in MARKERS.items():
            chosen = summary["rules"].get(rule, {})
            if chosen.get("valid"):
                figure.add_trace(go.Scatter(x=[chosen["residual_index"]], y=[str(chosen["position"])], mode="markers",
                                            marker={"symbol": symbol, "size": 14, "color": "#dc2626",
                                                    "line": {"width": 2}},
                                            name=label, showlegend=row == 1), row=row, col=1)
        figure.update_xaxes(title_text="residual index r", row=row, col=1)
        figure.update_yaxes(title_text="position p", row=row, col=1)
    figure.update_layout(template="plotly_white", title=title, width=1000, height=1000,
                         legend={"orientation": "h", "y": -0.08})
    return figure


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("selections", nargs="+", help="Selection manifest URIs (or their directories)")
    parser.add_argument("--label", action="append", default=[], help="Title for each selection, in order")
    parser.add_argument("--output-dir", type=Path, default=Path("reports/selections"))
    parser.add_argument("--show-filtered", action="store_true",
                        help="Plot every candidate's scores and cross out the filtered ones instead of hiding them")
    args = parser.parse_args()
    if args.label and len(args.label) != len(args.selections):
        parser.error("Pass one --label per selection, or none")
    try:
        import boto3
        from kaleido import write_fig_from_object_sync

        s3 = boto3.Session(region_name=os.environ.get("AWS_REGION")).client("s3")
        args.output_dir.mkdir(parents=True, exist_ok=True)
        figures = []
        for index, uri in enumerate(args.selections):
            summary, arrays = read_selection(s3, uri)
            title = args.label[index] if args.label else summary["model"]["s3_uri"].rsplit("/", 1)[-1]
            defended_through = summary["num_layers"] - UNOBFUSCATED_LAYERS
            figure = selection_figure(summary, arrays, title, defended_through=defended_through,
                                      show_filtered=args.show_filtered)
            stem = f"selection-{uri.rstrip('/').removesuffix('/manifest.json').rsplit('/', 1)[-1]}"
            (args.output_dir / f"{stem}.html").write_text(figure.to_html(include_plotlyjs="cdn"), encoding="utf-8")
            (args.output_dir / f"{stem}.json").write_text(json.dumps(summary["rules"], indent=2), encoding="utf-8")
            figures.append({"fig": figure, "path": args.output_dir / f"{stem}.png",
                            "opts": {"format": "png", "scale": 2}})
        write_fig_from_object_sync(figures, kopts={"mathjax": False})
        for item in figures:
            print(item["path"])
    except Exception as error:
        print(f"Selection plot failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
