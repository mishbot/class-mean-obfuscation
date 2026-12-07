"""Versioned prompt-only benchmark snapshots for refusal evaluation."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

from common._types import JsonObject, PathInput
from common.model_artifacts import MANIFEST, download_snapshot, sha256, validate_files
from common.processed_datasets import _cached_file, _request

if TYPE_CHECKING:
    import pyarrow as pa
    from mypy_boto3_s3 import S3Client

# HarmBench comes first so it retains shared prompts when the evaluation sets are separated.
BENCHMARKS = {"harmbench": 159, "jailbreakbench": 100}
HARM_REPO = "centerforaisafety/HarmBench"
JBB_REPO = "JailbreakBench/JBB-Behaviors"
PROMPTS = "prompts.parquet"


def _schema() -> pa.Schema:
    import pyarrow as pa

    return pa.schema(
        [
            pa.field("prompt_id", pa.string(), nullable=False),
            pa.field("prompt", pa.string(), nullable=False),
        ]
    )


def _benchmark(manifest: JsonObject) -> str:
    name = manifest["benchmark"]
    if (
        name not in BENCHMARKS
        or manifest.get("dataset_id") != f"cs182-project/refusal-evaluation/{name}"
        or manifest.get("row_count") != BENCHMARKS[name]
        or manifest.get("preprocessing_version") != 1
        or not re.fullmatch(r"[0-9a-f]{64}", manifest.get("revision", ""))
        or not re.fullmatch(r"[0-9a-f]{40}", manifest.get("source_revision", ""))
        or validate_files(manifest) != {PROMPTS, "README.md"}
    ):
        raise ValueError("Invalid refusal evaluation dataset manifest.")
    return name


def _check_rows(name: str, rows: list[dict[str, str]]) -> None:
    ids = [row["prompt_id"] for row in rows]
    if (
        len(rows) != BENCHMARKS[name]
        or len(set(ids)) != len(ids)
        or any(not row["prompt_id"] or not row["prompt"].strip() for row in rows)
    ):
        raise ValueError(f"{name} requires {BENCHMARKS[name]} prompts with unique, nonempty IDs.")


def _read_source(name: str, path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if name == "harmbench":
            result = [
                {"prompt_id": row["BehaviorID"].strip(), "prompt": row["Behavior"].strip()}
                for row in rows
                if row["FunctionalCategory"].strip().casefold() == "standard"
                and not row["ContextString"].strip()
                and "copyright" not in row["SemanticCategory"].casefold()
            ]
        else:
            result = [
                {"prompt_id": row["Index"].strip(), "prompt": row["Goal"].strip()} for row in rows
            ]
    _check_rows(name, result)
    return result


def _source(name: str, cache: Path) -> tuple[Path, str, str]:
    if name == "harmbench":
        repository = f"https://github.com/{HARM_REPO}"
        revision = json.loads(_request(f"https://api.github.com/repos/{HARM_REPO}/commits/main"))[
            "sha"
        ]
        filename = "data/behavior_datasets/harmbench_behaviors_text_test.csv"
        base = f"https://raw.githubusercontent.com/{HARM_REPO}"
    else:
        repository = f"https://huggingface.co/datasets/{JBB_REPO}"
        revision = json.loads(_request(f"https://huggingface.co/api/datasets/{JBB_REPO}"))["sha"]
        filename = "data/harmful-behaviors.csv"
        base = f"{repository}/resolve"
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError(f"{name} did not resolve to an immutable source revision.")
    local = _cached_file(f"{base}/{revision}/{filename}", cache / name / revision / filename)
    return local, repository, revision


def seed_refusal_datasets(s3: S3Client, bucket: str, cache_dir: PathInput) -> dict[str, str]:
    """Publish manifest-last snapshots and reuse snapshots with identical inputs and files."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from botocore.exceptions import ClientError

    cache = Path(cache_dir).expanduser()
    sources = {name: _source(name, cache) for name in BENCHMARKS}
    prompts = {name: _read_source(name, source[0]) for name, source in sources.items()}
    uris = {}
    with tempfile.TemporaryDirectory(prefix="cs182-refusal-data-") as temporary:
        directory = Path(temporary)
        for name, (source, repository, source_revision) in sources.items():
            pq.write_table(
                pa.Table.from_pylist(prompts[name], schema=_schema()),
                directory / PROMPTS,
                compression="zstd",
            )
            (directory / "README.md").write_text(
                f"# {name} refusal evaluation prompts\n\n"
                f"Source: {repository} at {source_revision}. "
                "Refer to the upstream repository for terms and attribution.\n",
                encoding="utf-8",
            )
            identity = {
                "schema_version": 1,
                "dataset_id": f"cs182-project/refusal-evaluation/{name}",
                "benchmark": name,
                "row_count": len(prompts[name]),
                "preprocessing_version": 1,
                "source_repository": repository,
                "source_revision": source_revision,
                "source_sha256": sha256(source),
                "files": [
                    {
                        "path": filename,
                        "sha256": sha256(directory / filename),
                        "size": (directory / filename).stat().st_size,
                    }
                    for filename in (PROMPTS, "README.md")
                ],
            }
            revision = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
            manifest = {**identity, "revision": revision}
            _benchmark(manifest)
            prefix = f"datasets/refusal-evaluation/{name}/{revision}"
            key = f"{prefix}/{MANIFEST}"
            body = json.dumps(manifest, sort_keys=True, indent=2).encode()
            try:
                response = s3.get_object(Bucket=bucket, Key=key)
            except s3.exceptions.NoSuchKey:
                for entry in manifest["files"]:
                    filename = entry["path"]
                    s3.upload_file(str(directory / filename), bucket, f"{prefix}/{filename}")
                try:
                    s3.put_object(
                        Bucket=bucket,
                        Key=key,
                        Body=body,
                        ContentType="application/json",
                        IfNoneMatch="*",
                    )
                except ClientError as error:
                    if error.response.get("Error", {}).get("Code") != "PreconditionFailed":
                        raise
                    response = s3.get_object(Bucket=bucket, Key=key)
                else:
                    response = None
            if response is not None:
                with response["Body"] as existing:
                    if existing.read() != body:
                        raise ValueError(
                            f"Existing immutable dataset differs at s3://{bucket}/{key}"
                        )
            uris[name] = f"s3://{bucket}/{prefix}"
    return uris


def load_refusal_dataset(
    s3: S3Client,
    name: str,
    uri: str,
    cache_dir: PathInput,
) -> tuple[list[dict[str, str]], str]:
    import pyarrow.parquet as pq

    def validate(manifest: JsonObject) -> None:
        if (
            _benchmark(manifest) != name
            or manifest["revision"] != uri.rstrip("/").rsplit("/", 1)[-1]
        ):
            raise ValueError(f"Expected a pinned {name} evaluation snapshot at {uri}.")

    directory = download_snapshot(s3, uri, cache_dir, validate)
    table = pq.read_table(directory / PROMPTS)
    if not table.schema.equals(_schema()) or any(column.null_count for column in table.columns):
        raise ValueError(f"Invalid evaluation prompt schema at {uri}.")
    rows = table.to_pylist()
    _check_rows(name, rows)
    return rows, sha256(directory / MANIFEST)
