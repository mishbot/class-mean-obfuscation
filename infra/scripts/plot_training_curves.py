#!/usr/bin/env python3
"""Plot a defender run's training curves: the three losses, their total and the validation checks.

Reads a training log (`metrics.jsonl`). Training records (every `log_every` steps) give
L_refuse, L_retain, L_obf (the class-mean loss, Eq. 5) and the weighted total
L_refuse + alpha * L_retain + lambda * L_obf. The warmup (lambda = 0) and the linear lambda ramp
are shaded, read from the run's `summary.json` config or from --warmup-steps/--ramp-steps.

The legacy v1 pipeline also logs validation checks every `eval_every` steps on prompts it does
not train on: the class-mean gap averaged over the trained layers and the 5 end-of-instruction
tokens (`gap_val`), and refusal rates of harmful and harmless prompts, judged by phrase matching
on 32 generated tokens. Those get two more panels; logs without them (the integrated pipeline's
streamed statistics) get the loss panel only. Writes PNG, HTML and CSV files.

Example:
  uv run --locked --extra analysis python infra/scripts/plot_training_curves.py \\
      report_v1/v1-training/metrics.jsonl
"""

import argparse
import csv
import json
from pathlib import Path
import sys

LOSSES = (
    ("loss", "Total", "#111827"),
    ("L_refuse", "L_refuse (refusal CE)", "#2563eb"),
    ("L_retain", "L_retain (retention KL)", "#16a34a"),
    ("L_obf", "L_obf (class-mean gap, Eq. 5)", "#dc2626"),
)


def load_log(path):
    """(training records, validation records), each sorted by step."""
    train, evaluations = [], []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        record = json.loads(line)
        if not isinstance(record, dict) or not isinstance(record.get("step"), int):
            raise ValueError(f"{path}:{number} is not a training-log record with an integer step.")
        # v1 marks every record with "kind"; the integrated pipeline logs training records only.
        kind = record.get("kind", "train")
        if kind == "eval":
            evaluations.append(record)
        elif kind == "train":
            if "L_obf" not in record:
                raise ValueError(f"{path}:{number} has no L_obf.")
            train.append(record)
        else:
            raise ValueError(f"{path}:{number} has unknown kind {kind!r}.")
    if not train:
        raise ValueError(f"{path} has no training records.")
    return sorted(train, key=lambda r: r["step"]), sorted(evaluations, key=lambda r: r["step"])


def schedule(summary_path, warmup_steps=None, ramp_steps=None):
    """(warmup_steps, ramp_steps, config) from the flags, else the run summary's config."""
    config = {}
    if summary_path is not None and Path(summary_path).exists():
        config = json.loads(Path(summary_path).read_text(encoding="utf-8")).get("config", {})
    warmup = warmup_steps if warmup_steps is not None else config.get("warmup_steps")
    ramp = ramp_steps if ramp_steps is not None else config.get("ramp_steps")
    return warmup, ramp, config


def training_figure(train, evaluations, *, warmup_steps=None, ramp_steps=None, n_val=None,
                    title="Defender training curves"):
    from plotly.subplots import make_subplots
    import plotly.graph_objects as go

    validation = f"validation prompts, {n_val} per class" if n_val else "validation prompts"
    titles = ["Training losses (log scale)"]
    if evaluations:
        titles += [f"Class-mean gap, Eq. 5 ({validation}; log scale)",
                   f"Refusal rate ({validation}; phrase match on 32 generated tokens)"]
    figure = make_subplots(rows=len(titles), cols=1, shared_xaxes=True, vertical_spacing=0.08,
                           subplot_titles=titles)
    steps = [record["step"] for record in train]
    for key, label, color in LOSSES:
        # A log axis cannot show 0 (L_retain is exactly 0 at the first step, before any update).
        values = [record.get(key) if (record.get(key) or 0) > 0 else None for record in train]
        figure.add_trace(go.Scatter(x=steps, y=values, name=label, mode="lines",
                                    line={"color": color, "width": 2.5 if key == "loss" else 1.5}),
                         row=1, col=1)
    figure.update_yaxes(type="log", title_text="loss", row=1, col=1)
    if evaluations:
        eval_steps = [record["step"] for record in evaluations]
        figure.add_trace(go.Scatter(x=eval_steps, y=[record["gap_val"] for record in evaluations],
                                    name="Class-mean gap (validation)", mode="lines+markers",
                                    line={"color": "#dc2626", "dash": "dash"}), row=2, col=1)
        figure.update_yaxes(type="log", title_text="gap", row=2, col=1)
        for key, label, color in (("refusal_rate_harmful", "Harmful prompts refused", "#9333ea"),
                                  ("refusal_rate_benign", "Harmless prompts refused", "#f59e0b")):
            figure.add_trace(go.Scatter(x=eval_steps, y=[record[key] for record in evaluations], name=label,
                                        mode="lines+markers", line={"color": color}), row=3, col=1)
        figure.update_yaxes(range=[0, 1.03], tickformat=".0%", title_text="refused", row=3, col=1)
    # Shade every panel; label the bands once, on the top panel.
    if warmup_steps:
        figure.add_vrect(x0=0, x1=warmup_steps, fillcolor="#9ca3af", opacity=0.2, line_width=0, row="all", col=1)
        figure.add_annotation(x=warmup_steps / 2, y=1, xref="x", yref="y domain", text="λ = 0",
                              showarrow=False, yanchor="bottom", row=1, col=1)
    if ramp_steps:
        start = warmup_steps or 0
        figure.add_vrect(x0=start, x1=start + ramp_steps, fillcolor="#9ca3af", opacity=0.08, line_width=0,
                         row="all", col=1)
        figure.add_annotation(x=start + ramp_steps / 2, y=1, xref="x", yref="y domain", text="λ ramp",
                              showarrow=False, yanchor="bottom", row=1, col=1)
    figure.update_xaxes(title_text="training step", row=len(titles), col=1)
    figure.update_layout(template="plotly_white", title=title, width=1000, height=330 * len(titles) + 120,
                         legend={"orientation": "h", "y": -0.08})
    return figure


def csv_rows(train, evaluations):
    """Long format: one (kind, step, metric, value) row per logged number."""
    for record in train:
        for key in ("loss", "L_refuse", "L_retain", "L_obf", "lambda", "alpha"):
            if key in record:
                yield {"kind": "train", "step": record["step"], "metric": key, "value": record[key]}
    for record in evaluations:
        for key in ("gap_val", "refusal_rate_harmful", "refusal_rate_benign"):
            yield {"kind": "eval", "step": record["step"], "metric": key, "value": record[key]}
        for layer, value in enumerate(record.get("gap_per_layer", [])):
            yield {"kind": "eval", "step": record["step"], "metric": f"gap_layer_{layer}", "value": value}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("log", type=Path, help="metrics.jsonl of a defender run")
    parser.add_argument("--summary", type=Path,
                        help="The run's summary.json with its config (default: next to the log)")
    parser.add_argument("--warmup-steps", type=int, help="Override the config's warmup_steps")
    parser.add_argument("--ramp-steps", type=int, help="Override the config's ramp_steps")
    parser.add_argument("--title", default="Defender training curves")
    parser.add_argument("--output-dir", type=Path, default=Path("report_v2/images/training-curves"))
    args = parser.parse_args()
    try:
        from kaleido import write_fig_from_object_sync

        train, evaluations = load_log(args.log)
        summary = args.summary or args.log.with_name("summary.json")
        warmup, ramp, config = schedule(summary, args.warmup_steps, args.ramp_steps)
        figure = training_figure(train, evaluations, warmup_steps=warmup, ramp_steps=ramp,
                                 n_val=config.get("n_val"), title=args.title)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        stem = args.output_dir / "training-curves"
        with stem.with_suffix(".csv").open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=["kind", "step", "metric", "value"])
            writer.writeheader()
            writer.writerows(csv_rows(train, evaluations))
        stem.with_suffix(".html").write_text(figure.to_html(include_plotlyjs="cdn"), encoding="utf-8")
        write_fig_from_object_sync([{"fig": figure, "path": stem.with_suffix(".png"),
                                     "opts": {"format": "png", "scale": 2}}], kopts={"mathjax": False})
        for suffix in (".png", ".html", ".csv"):
            print(stem.with_suffix(suffix))
    except Exception as error:
        print(f"Training-curve plot failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
