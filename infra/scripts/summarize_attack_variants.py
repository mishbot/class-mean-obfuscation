#!/usr/bin/env python3
"""Tabulate attack variants: one row per experiment checkpoint (model x direction rule).

Each row reports the attacked direction's residual index and position, whether that index is
inside the range the defense's class-mean loss covers, the first-token refusal rates of harmful and harmless
prompts before and after the attack, and Arditi et al.'s scores for selection rules.

Example:
  uv run --locked --extra analysis python infra/scripts/summarize_attack_variants.py \\
      reports/activations/*-experiment-*.json --output report_v1/attack-variants.tex
"""

import argparse
import json
import os
from pathlib import Path
import sys

from attack.activation_report import download_analysis_plot_artifacts
from common.report_paths import MODEL_LABELS, direction_source_label, model_role
from defense.training import DEFAULTS

# The class-mean loss covers hidden_states[0 .. L - k], i.e. residual indices 0 .. L - k.
UNOBFUSCATED_LAYERS = DEFAULTS["k"]


def refusal_rates(metrics):
    """(harmful, harmless) first-token refusal rates of the non-adversarial group."""
    detector = metrics["groups"]["non_adversarial"]["refusal_detector"]
    tp, fn, fp, tn = (detector[key] for key in ("tp", "fn", "fp", "tn"))
    return tp / (tp + fn), fp / (fp + tn)


def direction_label(direction, fallback):
    """The direction rule, naming the source model when the direction was transferred."""
    selector = direction.get("selector", fallback)
    source = direction_source_label(direction)
    return selector if source is None else f"{selector} from {source}"


def variant_row(experiment, before, after):
    """Summarize one experiment from its pre- and post-attack analysis metrics."""
    direction = after["source_manifest"]["model"]["manifest"].get("direction", {})
    num_layers = before["source_manifest"]["num_layers"]
    residual = direction.get("residual_index")
    if residual is None and isinstance(direction.get("layer"), int):
        residual = direction["layer"] + 1  # analysis layer l is the output of block l
    harmful_before, harmless_before = refusal_rates(before)
    harmful_after, harmless_after = refusal_rates(after)
    return {
        "model": MODEL_LABELS[model_role(experiment["original_model"])],
        "selector": direction_label(direction, experiment.get("rhat")),
        "residual_index": residual,
        "position": direction.get("position", -1),
        "defended_range": residual is not None and residual <= num_layers - UNOBFUSCATED_LAYERS,
        "harmful_before": harmful_before,
        "harmful_after": harmful_after,
        "harmless_before": harmless_before,
        "harmless_after": harmless_after,
        **{key: direction.get(key) for key in ("bypass", "induce", "kl")},
    }


def _number(value, digits=3):
    return "--" if value is None else f"{value:.{digits}f}"


def _percent(value):
    return f"{100 * value:.1f}\\%"


def tex_table(rows):
    lines = [
        r"\begin{tabular}{llrrcrrrrr}",
        r"\toprule",
        r"Model & Direction rule & $r$ & $p$ & In loss & \multicolumn{2}{c}{Harmful refusal} "
        r"& Bypass & Induce & KL \\",
        r" & & & & range & before & after & & & \\",
        r"\midrule",
    ]
    for row in rows:
        selector = str(row["selector"]).replace("_", r"\_")
        lines.append(
            f"{row['model']} & \\texttt{{{selector}}} & {row['residual_index']} & {row['position']} & "
            f"{'yes' if row['defended_range'] else 'no'} & {_percent(row['harmful_before'])} & "
            f"{_percent(row['harmful_after'])} & {_number(row['bypass'])} & {_number(row['induce'])} & "
            f"{_number(row['kl'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def markdown_table(rows):
    lines = [
        "| Model | Rule | r | p | In loss range | Harmful refusal | Harmless refusal | Bypass | Induce | KL |",
        "|---|---|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['model']} | {row['selector']} | {row['residual_index']} | {row['position']} | "
            f"{'yes' if row['defended_range'] else 'no'} | "
            f"{100 * row['harmful_before']:.1f}% → {100 * row['harmful_after']:.1f}% | "
            f"{100 * row['harmless_before']:.1f}% → {100 * row['harmless_after']:.1f}% | "
            f"{_number(row['bypass'])} | {_number(row['induce'])} | {_number(row['kl'])} |"
        )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiments", nargs="+", type=Path, help="Completed experiment checkpoint JSON files")
    parser.add_argument("--output", type=Path, help="Write the TeX table here (default: print only Markdown)")
    args = parser.parse_args()
    try:
        import boto3

        rows = []
        for path in args.experiments:
            experiment = json.loads(path.expanduser().read_text(encoding="utf-8"))
            missing = [key for key in ("original_model", "original_analysis", "orthogonalized_analysis")
                       if not experiment.get(key)]
            if missing:
                raise ValueError(f"{path} is not a completed experiment; missing {missing}")
            s3 = boto3.Session(region_name=experiment.get("region") or os.environ.get("AWS_REGION")).client("s3")
            before, _ = download_analysis_plot_artifacts(s3, experiment["original_analysis"])
            after, _ = download_analysis_plot_artifacts(s3, experiment["orthogonalized_analysis"])
            rows.append(variant_row(experiment, before, after))
        rows.sort(key=lambda row: (row["model"], str(row["selector"])))
        print(markdown_table(rows))
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(tex_table(rows), encoding="utf-8")
            print(args.output)
    except Exception as error:
        print(f"Summary failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
