"""Publish a finished train_v1.py run's merged weights to the models bucket, with its training record.

Runs in the repository's environment (the `seed` extra has boto3); reproduce/modal_train.py calls it
on Modal after training. The model is named <name>-<uuid> and its manifest carries the run's
merged/training/training.json as `training` provenance, so the held-out evaluations find the
training pools in the snapshot itself.

    uv run --locked --extra seed python reproduce/publish_trained.py \
        --run-dir reproduce/out/train/v1-seed1 --bucket BUCKET --name Qwen-1_8B-Chat-v1-seed1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from infra.modal._aws import configure_aws  # noqa: E402
from provisioning.model_import import import_model  # noqa: E402

# evaluation.refusal_evaluation.LEGACY_TRAINING_KIND; importing it would need the ML extras.
LEGACY_TRAINING_KIND = "legacy_v1"


def publish(run_dir: Path, bucket: str, name: str, source: dict) -> str:
    import boto3
    from botocore.config import Config

    record_path = run_dir / "merged" / "training" / "training.json"
    if not record_path.is_file():
        raise SystemExit(f"{record_path} is missing; publish only runs that train_v1.py finished.")
    record = json.loads(record_path.read_text())
    if record.get("kind") != LEGACY_TRAINING_KIND or record.get("dry_run"):
        raise SystemExit(f"{run_dir} is not a finished full training run ({record.get('kind')}, dry run: "
                         f"{record.get('dry_run')}).")
    configure_aws()  # on Modal with an OIDC role; does nothing with forwarded keys
    s3 = boto3.client("s3", config=Config(retries={"mode": "standard", "max_attempts": 5}))
    return import_model(s3, run_dir / "merged", bucket, name=name, source=source, training=record)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--bucket", required=True)
    parser.add_argument("--name", required=True, help="model name; a unique suffix is added")
    parser.add_argument("--source-json", default="{}", help="where the run's files came from, as JSON")
    args = parser.parse_args(argv)
    print(publish(args.run_dir, args.bucket, args.name, json.loads(args.source_json)))


if __name__ == "__main__":
    main()
