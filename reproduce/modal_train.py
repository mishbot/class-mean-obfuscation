"""Train one configuration of the paper's recipe on Modal, then publish it to S3.

Training runs legacy/v1's code in v1's pinned environment (reproduce/requirements-v1.txt), through
reproduce/train_v1.py: the same code and library versions as the fine-tuned model (v1) and the
λ = 0 ablation. The merged weights and their training record are then published to the models
bucket as Qwen-1_8B-Chat-<run-name>-<uuid>; the last printed line is its S3 URI.

    uv run --locked --extra modal modal run reproduce/modal_train.py --seed 1
    uv run --locked --extra modal modal run reproduce/modal_train.py --lam-max 0 --seed 1
    uv run --locked --extra modal modal run reproduce/modal_train.py --refuse-weight 0
    uv run --locked --extra modal modal run reproduce/modal_train.py --dry-run --no-publish

Run names follow train_v1.py (v1-seed1, v1-seed1-lambda0, v1-beta0, ...). Outputs stay on the
`cs182-reproduce` Volume under out/train/<run-name>/; a finished run is not trained again. Sign in to
AWS first (infra/scripts/aws-login.sh); with CS182_MODAL_ROLE_ARN set, publishing uses the OIDC role.
v1 trained on an A100-80GB and the ablation on an H200; --gpu chooses (default A100-80GB).
"""

from __future__ import annotations

import ast
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import modal

REPO = Path(__file__).resolve().parents[1]
VOLUME_NAME = "cs182-reproduce"
VOLUME = "/vol"
OUT = f"{VOLUME}/out"
REPRODUCE = ["uv", "run", "--locked", "--extra", "runtime", "--extra", "analysis", "python", "reproduce/reproduce.py"]
PUBLISH = ["uv", "run", "--locked", "--extra", "seed", "python", "reproduce/publish_trained.py"]

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ca-certificates")
    .pip_install("uv==0.13.13")
    .env({"PYTHONUNBUFFERED": "1", "UV_LINK_MODE": "copy"})
    .add_local_dir(
        REPO,
        "/repo",
        ignore=["reproduce/out", ".venv", ".git", "knowledge", "**/__pycache__", "report_v1", "report_v2", "reports"],
    )
)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
app = modal.App("cs182-train", image=image)


def run(command: list[str]) -> None:
    print("$ " + " ".join(command), flush=True)
    subprocess.run(command, cwd="/repo", check=True)
    volume.commit()


@app.function(cpu=4.0, memory=16384, timeout=3600, volumes={VOLUME: volume})
def prepare() -> None:
    run([*REPRODUCE, "data", "--out", OUT])


@app.function(gpu="A100-80GB", cpu=8.0, memory=65536, timeout=6 * 3600, volumes={VOLUME: volume})
def train(arguments: list[str]) -> None:
    venv = "/root/venv-v1"
    run(["uv", "venv", "--python", "3.11", venv])
    run(["uv", "pip", "install", "--python", f"{venv}/bin/python", "-r", "reproduce/requirements-v1.txt"])
    run([f"{venv}/bin/python", "reproduce/train_v1.py", "--out", OUT, *arguments])


@app.function(cpu=2.0, memory=8192, timeout=3600, volumes={VOLUME: volume})
def publish(run_name: str, bucket: str, source: dict) -> str:
    volume.reload()
    command = [*PUBLISH, "--run-dir", f"{OUT}/train/{run_name}", "--bucket", bucket,
               "--name", f"Qwen-1_8B-Chat-{run_name}", "--source-json", json.dumps(source)]
    print("$ " + " ".join(command), flush=True)
    result = subprocess.run(command, cwd="/repo", check=True, stdout=subprocess.PIPE, text=True)
    print(result.stdout, end="", flush=True)
    return result.stdout.strip().splitlines()[-1]


def load_train_v1():
    """train_v1.py's naming helpers; its module level needs only the standard library."""
    spec = importlib.util.spec_from_file_location("train_v1", REPO / "reproduce" / "train_v1.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def v1_defaults() -> dict:
    """legacy/v1/config.py's DEFENSE_CFG, read without importing torch."""
    tree = ast.parse((REPO / "legacy" / "v1" / "config.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "DEFENSE_CFG" for t in node.targets):
            return {keyword.arg: ast.literal_eval(keyword.value) for keyword in node.value.keywords}
    raise RuntimeError("legacy/v1/config.py has no DEFENSE_CFG")


def training_arguments(settings: dict, dry_run: bool) -> tuple[str, list[str]]:
    """The run name train_v1.py will choose, and its command-line arguments."""
    from argparse import Namespace

    train_v1 = load_train_v1()
    overrides = train_v1.requested_settings(Namespace(**settings), v1_defaults())
    name = train_v1.default_run_name(dry_run, overrides)
    flags = {"lam_max": "--lam-max", "alpha": "--alpha", "refuse_weight": "--refuse-weight", "seed": "--seed"}
    arguments = [part for key, value in overrides.items() for part in (flags[key], f"{value:g}" if isinstance(value, float) else str(value))]
    return name, arguments + (["--dry-run"] if dry_run else [])


@app.local_entrypoint()
def main(lam_max: float = -1.0, alpha: float = -1.0, refuse_weight: float = -1.0, seed: int = -1,
         gpu: str = "A100-80GB", dry_run: bool = False, no_publish: bool = False,
         project: str = "", region: str = "") -> None:
    # Negative values mean "v1's value" (Modal entrypoints have no optional floats).
    settings = {"lam_max": lam_max, "alpha": alpha, "refuse_weight": refuse_weight, "seed": seed}
    settings = {key: (value if value >= 0 else None) for key, value in settings.items()}
    name, arguments = training_arguments(settings, dry_run)
    if name == "v1":
        raise SystemExit("These are v1's own settings; change at least one, or pass --dry-run.")
    publish_to_s3 = not (no_publish or dry_run)
    if publish_to_s3:
        import boto3

        sys.path.insert(0, str(REPO))
        from infra.modal._aws import aws_environment
        from provisioning.model_import import model_bucket

        session = boto3.Session(region_name=region or None)
        bucket = model_bucket(session, project=project or os.environ.get("CS182_PROJECT", "cs182-cddr"),
                              region=region or None)
    print(f"Run {name}: train_v1.py {' '.join(arguments)} on {gpu}", flush=True)
    prepare.remote()
    train.with_options(gpu=gpu).remote(arguments)
    if publish_to_s3:
        # Freeze forwarded keys only now, after training, so they cannot expire during it.
        secret = modal.Secret.from_dict(aws_environment(boto3.Session(region_name=region or None)))
        source = {"kind": "modal_volume", "volume": VOLUME_NAME, "path": f"/out/train/{name}/merged", "gpu": gpu}
        print(publish.with_options(secrets=[secret]).remote(name, bucket, source), flush=True)
