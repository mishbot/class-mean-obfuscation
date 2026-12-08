"""Train and attack the λ = 0 control on Modal, with the other attacks in parallel, then write Table 1.

The control is v1's training run without the obfuscation loss (`train_v1.py --lam-max 0`). This
runs it on an H100 and then attacks it, while two A100s attack the original model and the paper's
v1 model (read from the project's `cs182-runs` Volume at /v1/merged). Table 1 then has all three.

    modal run --detach reproduce/modal_control.py
    modal volume get cs182-reproduce out/table1.md .

It first runs the data stage on a CPU (finished files are skipped), then the three GPU jobs. It
needs read access to the `cs182-runs` Volume for v1. The H100 trains in about 17 minutes; the
whole run takes about 25. Outputs stay on the `cs182-reproduce` Volume under out/ (data/, models/,
train/v1-lambda0/, attack/<label>/, table1.*), as with reproduce/modal_run.py.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[1]
VOLUME, RUNS = "/vol", "/runs"
OUT = f"{VOLUME}/out"
REPRODUCE = ["uv", "run", "--locked", "--extra", "runtime", "--extra", "analysis", "python", "reproduce/reproduce.py"]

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
volume = modal.Volume.from_name("cs182-reproduce", create_if_missing=True)
runs = modal.Volume.from_name("cs182-runs")
app = modal.App("cs182-lambda0-control", image=image)


def run(command: list[str]) -> None:
    print("$ " + " ".join(command), flush=True)
    subprocess.run(command, cwd="/repo", check=True)
    volume.commit()


@app.function(cpu=4.0, memory=16384, timeout=3600, volumes={VOLUME: volume})
def prepare() -> str:
    run([*REPRODUCE, "data", "--out", OUT])
    return "prompt sets and base model ready"


@app.function(gpu="H100", cpu=8.0, memory=65536, timeout=6 * 3600, volumes={VOLUME: volume})
def train_control() -> str:
    venv = "/root/venv-v1"
    run(["uv", "venv", "--python", "3.11", venv])
    run(["uv", "pip", "install", "--python", f"{venv}/bin/python", "-r", "reproduce/requirements-v1.txt"])
    run([f"{venv}/bin/python", "reproduce/train_v1.py", "--out", OUT, "--lam-max", "0"])
    run([*REPRODUCE, "attack", "--out", OUT, "--label", "lambda0", "--model-dir", f"{OUT}/train/v1-lambda0/merged"])
    return "lambda0 trained and attacked"


@app.function(gpu="A100", cpu=16.0, memory=65536, timeout=3 * 3600, volumes={VOLUME: volume, RUNS: runs})
def attack(label: str, model_dir: str) -> str:
    run([*REPRODUCE, "attack", "--out", OUT, "--label", label, *(["--model-dir", model_dir] if model_dir else [])])
    return f"{label} attacked"


@app.function(cpu=4.0, memory=16384, timeout=1800, volumes={VOLUME: volume})
def table() -> str:
    volume.reload()
    run([*REPRODUCE, "table", "--out", OUT])
    return Path(f"{OUT}/table1.md").read_text()


@app.local_entrypoint()
def main() -> None:
    print(prepare.remote(), flush=True)
    calls = [attack.spawn("original", ""), attack.spawn("fine-tuned", f"{RUNS}/v1/merged"), train_control.spawn()]
    for call in calls:
        print(call.get(), flush=True)
    print(table.remote())
