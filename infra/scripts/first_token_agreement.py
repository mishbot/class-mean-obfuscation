#!/usr/bin/env python3
"""Compare the first-token refusal metric with a held-out evaluation's full-reply labels.

Reads the evaluation's summary.json (pinned model and dataset URIs) and labels.json, re-loads the
same prompts and models from S3, scores each prompt's first reply token with one forward pass (no
generation), and writes agreement.json and agreement.md. Runs on CPU, or CUDA when available.

Example:
  uv run --locked --extra runtime python infra/scripts/first_token_agreement.py \\
      report_v1/held-out-refusal --output-dir report_v2/first-token-agreement
"""

import argparse
import json
import os
from pathlib import Path
import sys

from evaluation.first_token_agreement import markdown_report, score_held_out_evaluation


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("evaluation_dir", type=Path, help="Held-out refusal output with summary.json and labels.json")
    parser.add_argument("--output-dir", type=Path, default=Path("report_v2/first-token-agreement"))
    parser.add_argument("--cache-dir", type=Path, default=Path("~/.cache/cs182-project"),
                        help="Where model and dataset snapshots are downloaded")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--region", default=os.environ.get("AWS_REGION", "us-east-1"))
    args = parser.parse_args()
    try:
        import boto3

        s3 = boto3.Session(region_name=args.region).client("s3")
        result = score_held_out_evaluation(
            s3, args.evaluation_dir, args.cache_dir.expanduser(), args.device, args.batch_size
        )
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "agreement.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        (args.output_dir / "agreement.md").write_text(markdown_report(result), encoding="utf-8")
        for name in ("agreement.json", "agreement.md"):
            print(args.output_dir / name)
    except Exception as error:
        print(f"First-token agreement failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
