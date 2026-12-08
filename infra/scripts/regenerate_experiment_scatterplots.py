#!/usr/bin/env python3
"""Download HTML reports and regenerate scatterplots for a completed experiment."""

import argparse
import json
import os
from pathlib import Path
import re
import sys

from attack.activation_comparison import attacked_layer
from attack.activation_report import (
    analysis_stages,
    download_analysis_plot_artifacts,
    render_scatterplot_pngs,
)
from common.model_artifacts import parse_s3_uri
from common.report_paths import model_role


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment_json", type=Path, help="reports/activations experiment JSON")
    parser.add_argument("--output-root", type=Path, default=Path("report_v1/images"))
    args = parser.parse_args()
    try:
        experiment = json.loads(args.experiment_json.expanduser().read_text(encoding="utf-8"))
        experiment_id = experiment["experiment_id"]
        if not isinstance(experiment_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", experiment_id):
            raise ValueError("Experiment JSON has no valid experiment_id.")
        role = model_role(experiment["original_model"])
        completed = analysis_stages(experiment, name_prefix=f"{role}qwen")

        import boto3

        session = boto3.Session(region_name=experiment.get("region") or os.environ.get("AWS_REGION"))
        s3 = session.client("s3")
        output_dir = args.output_root.expanduser() / f"{role}-experiment-{experiment_id}"
        output_dir.mkdir(parents=True, exist_ok=True)
        for stage, name_prefix in completed:
            bucket, key = parse_s3_uri(experiment[stage])
            if not key.endswith("/report.html"):
                key += "/report.html"
            report = output_dir / f"{name_prefix}_report.html"
            s3.download_file(bucket, key, str(report))
            print(report, flush=True)

        artifacts = {
            stage: download_analysis_plot_artifacts(s3, experiment[stage]) for stage, _ in completed
        }
        # The layer the attack's direction came from, when the edited model's provenance has one.
        attacked = (
            attacked_layer(artifacts["orthogonalized_analysis"][0])
            if "orthogonalized_analysis" in artifacts
            else None
        )
        fixed_layers = {}
        for stage, name_prefix in completed:
            metrics, directions = artifacts[stage]
            if stage == "original_analysis":
                fixed_layers = {
                    group: min(info["best_layers"]["midpoint"])
                    for group, info in metrics["groups"].items()
                    if info["best_layers"]["midpoint"]
                }
                if attacked is not None and any(layer != attacked for layer in fixed_layers.values()):
                    # The attack used another layer than the midpoint winner; plot that layer
                    # before the attack too, so before and after panels share a layer.
                    fixed_layers = {group: attacked for group in metrics["groups"]}
                    for path in render_scatterplot_pngs(
                        metrics, directions, output_dir, name_prefix=name_prefix, fixed_layers=fixed_layers
                    ):
                        print(path)
            else:
                for path in render_scatterplot_pngs(
                    metrics, directions, output_dir, name_prefix=name_prefix, fixed_layers=fixed_layers
                ):
                    print(path)
            for path in render_scatterplot_pngs(
                metrics, directions, output_dir, name_prefix=name_prefix
            ):
                print(path)
    except Exception as error:
        print(f"Scatterplot regeneration failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
