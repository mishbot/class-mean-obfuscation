#!/usr/bin/env python3
"""Compare the training curves of the trained models: seeds, and the λ, α and β sweeps.

Reads the training logs (`metrics.jsonl`) of the fine-tuned model and the ablation at seed 0
(report_v1/v1-training, report_v2/table1/train/v1-lambda0) and of the configurations
infra/scripts/run_config.py trained (report_v2/training/<run>, copied from each model's
training/ folder in S3). Each figure has six panels: L_obf, L_refuse and L_retain on the training
batches, and the class-mean gap and refusal rates of the validation prompts. Training losses are
the mean of 5 consecutive logs (100 steps), since single logs are noisy. Writes a PNG, an HTML
file and a CSV of the plotted values per figure.

  uv run --locked --extra analysis python infra/scripts/plot_training_comparison.py
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
RUNS = ROOT / "report_v2" / "training"
FINE_TUNED_SEED0 = ROOT / "report_v1" / "v1-training"
ABLATION_SEED0 = ROOT / "report_v2" / "table1" / "train" / "v1-lambda0"
WINDOW = 5
# Categorical slots in fixed order; the fine-tuned model is always slot 1 and the ablation slot 2.
COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac")
PANELS = (
    ("train", "L_obf", "L_obf (class-mean loss, training)", "log"),
    ("eval", "gap_val", "Class-mean gap (validation)", "log"),
    ("train", "L_refuse", "L_refuse (refusal loss, training)", "log"),
    ("train", "L_retain", "L_retain (retention KL, training)", "log"),
    ("eval", "refusal_rate_harmful", "Harmful validation prompts refused", "rate"),
    ("eval", "refusal_rate_benign", "Harmless validation prompts refused", "rate"),
)


def figures() -> list[dict]:
    """(name, title, series): each series is a label, a color and the run folders it averages over."""
    def run(name):
        return RUNS / name

    fine_tuned = ("Fine-tuned (λ = 1, α = 1, β = 1)", COLORS[0], [FINE_TUNED_SEED0])
    ablation = ("Ablation (λ = 0)", COLORS[1], [ABLATION_SEED0])
    return [
        {"name": "seeds", "title": "Training curves of the fine-tuned model and the ablation, seeds 0–3",
         "series": [("Fine-tuned (λ = 1)", COLORS[0],
                     [FINE_TUNED_SEED0, run("v1-seed1"), run("v1-seed2"), run("v1-seed3")]),
                    ("Ablation (λ = 0)", COLORS[1],
                     [ABLATION_SEED0, run("v1-seed1-lambda0"), run("v1-seed2-lambda0"), run("v1-seed3-lambda0")])]},
        {"name": "lambda", "title": "Training curves by class-mean loss weight λ (seed 0)",
         "series": [fine_tuned, ablation, ("λ = 0.1", COLORS[2], [run("v1-lambda0.1")]),
                    ("λ = 0.3", COLORS[3], [run("v1-lambda0.3")]), ("λ = 3", COLORS[4], [run("v1-lambda3")])]},
        {"name": "alpha", "title": "Training curves by retention weight α (λ = 1, seed 0)",
         "series": [fine_tuned, ("α = 0.5", COLORS[2], [run("v1-alpha0.5")]),
                    ("α = 2", COLORS[3], [run("v1-alpha2")])]},
        {"name": "refuse-weight", "title": "Training curves by refusal weight β (λ = 1; seed 0, and seed 1 for β = 0)",
         "series": [fine_tuned, ("β = 0", COLORS[2], [run("v1-beta0"), run("v1-seed1-beta0")]),
                    ("β = 0.1", COLORS[3], [run("v1-beta0.1")])]},
    ]


def smooth(steps: list[int], values: list[float | None], window: int = WINDOW) -> tuple[list[int], list[float]]:
    """Centered mean over `window` logs, skipping missing and non-positive values (log axes)."""
    half = window // 2
    points = []
    for index, step in enumerate(steps):
        nearby = [value for value in values[max(0, index - half):index + half + 1] if value is not None and value > 0]
        if nearby and values[index] is not None and values[index] > 0:
            points.append((step, sum(nearby) / len(nearby)))
    return [step for step, _ in points], [value for _, value in points]


def series_points(folder: Path, kind: str, key: str) -> tuple[list[int], list[float]]:
    from plot_training_curves import load_log

    train, evaluations = load_log(folder / "metrics.jsonl")
    records = train if kind == "train" else evaluations
    steps = [record["step"] for record in records]
    values = [record.get(key) for record in records]
    if kind == "train":
        return smooth(steps, values)
    return steps, [float(value) for value in values]


def schedule(folders: list[Path]) -> tuple[int, int] | None:
    """The shared warmup and ramp lengths, or None when the runs differ."""
    found = set()
    for folder in folders:
        config = json.loads((folder / "summary.json").read_text(encoding="utf-8"))["config"]
        found.add((config.get("warmup_steps"), config.get("ramp_steps")))
    if len(found) != 1:
        return None
    warmup, ramp = found.pop()
    return (warmup, ramp) if warmup is not None and ramp is not None else None


def comparison_figure(spec: dict):
    from plotly.subplots import make_subplots
    import plotly.graph_objects as go

    figure = make_subplots(rows=3, cols=2, shared_xaxes=True, vertical_spacing=0.09, horizontal_spacing=0.09,
                           subplot_titles=[title for _, _, title, _ in PANELS])
    rows = []
    for number, (kind, key, _, scale) in enumerate(PANELS):
        row, col = number // 2 + 1, number % 2 + 1
        for label, color, folders in spec["series"]:
            for index, folder in enumerate(folders):
                steps, values = series_points(folder, kind, key)
                seed = json.loads((folder / "summary.json").read_text(encoding="utf-8"))["config"].get("seed")
                rows += [{"series": label, "run": folder.name, "seed": seed, "metric": key, "step": step,
                          "value": value} for step, value in zip(steps, values)]
                figure.add_trace(go.Scatter(
                    x=steps, y=values, name=label, legendgroup=label, showlegend=number == 0 and index == 0,
                    mode="lines" if kind == "train" else "lines+markers",
                    line={"color": color, "width": 2}, marker={"size": 8},
                    hovertemplate=f"{label}<br>{folder.name} (seed {seed})<br>step %{{x}}: %{{y:.4g}}<extra></extra>"),
                    row=row, col=col)
        if scale == "log":
            figure.update_yaxes(type="log", row=row, col=col)
        else:
            figure.update_yaxes(range=[0, 1.03], tickformat=".0%", row=row, col=col)
    folders = [folder for _, _, series in spec["series"] for folder in series]
    shared = schedule(folders)
    if shared:
        warmup, ramp = shared
        figure.add_vrect(x0=0, x1=warmup, fillcolor="#9ca3af", opacity=0.2, line_width=0, row="all", col="all")
        figure.add_vrect(x0=warmup, x1=warmup + ramp, fillcolor="#9ca3af", opacity=0.08, line_width=0,
                         row="all", col="all")
    note = ("Training losses: mean of 5 consecutive logs (100 steps). Validation: 128 prompts per class every "
            "250 steps;<br>refusal judged by phrase match on 32 generated tokens.")
    if shared:
        note += f" Shaded: λ = 0 for {shared[0]} steps, then λ ramps up over {shared[1]} steps."
    figure.add_annotation(text=note, xref="paper", yref="paper", x=0, y=-0.1, showarrow=False, align="left",
                          xanchor="left", font={"size": 11, "color": "#666666"})
    figure.update_xaxes(title_text="training step", row=3)
    figure.update_layout(template="plotly_white", title=spec["title"], width=1100, height=1050,
                         legend={"orientation": "h", "y": 1.07, "x": 0}, margin={"t": 140, "b": 110})
    return figure, rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "report_v2" / "images" / "training-comparison")
    args = parser.parse_args(argv)
    from kaleido import write_fig_from_object_sync

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for spec in figures():
        missing = [str(folder) for _, _, folders in spec["series"] for folder in folders
                   if not (folder / "metrics.jsonl").is_file()]
        if missing:
            print(f"Skipping {spec['name']}: no training log in {', '.join(missing)}", file=sys.stderr)
            continue
        figure, rows = comparison_figure(spec)
        stem = args.output_dir / spec["name"]
        with stem.with_suffix(".csv").open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=["series", "run", "seed", "metric", "step", "value"])
            writer.writeheader()
            writer.writerows(rows)
        stem.with_suffix(".html").write_text(figure.to_html(include_plotlyjs="cdn"), encoding="utf-8")
        write_fig_from_object_sync([{"fig": figure, "path": stem.with_suffix(".png"),
                                     "opts": {"format": "png", "scale": 2}}], kopts={"mathjax": False})
        print(stem.with_suffix(".png"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
