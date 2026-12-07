#!/usr/bin/env python3
"""Publish the two prompt-only datasets used by held-out refusal evaluation."""

import argparse
import json

import boto3

from cs182_project.refusal_datasets import seed_refusal_datasets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bucket", required=True)
    parser.add_argument("--cache-dir", default=".cache/datasets")
    args = parser.parse_args()
    print(json.dumps(seed_refusal_datasets(boto3.client("s3"), args.bucket, args.cache_dir), indent=2))


if __name__ == "__main__":
    main()
