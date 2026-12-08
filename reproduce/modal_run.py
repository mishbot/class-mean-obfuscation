"""Run reproduce/run_all.sh on a Modal A100 80GB, for anyone without a local NVIDIA GPU.

    pip install modal && modal setup                 # once; needs a Modal account
    modal run --detach reproduce/modal_run.py        # the whole reproduction
    modal volume get cs182-reproduce out/table1.md .

Outputs (models, training logs, attack results, Table 1) stay on the Modal Volume
`cs182-reproduce` under out/, so a rerun skips finished steps. This uses only your own
Modal account and public downloads; it needs none of the project's AWS resources.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[1]
VOLUME = "/vol"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ca-certificates")
    .pip_install("uv==0.13.13")
    .add_local_dir(
        REPO,
        "/repo",
        ignore=["reproduce/out", ".venv", ".git", "knowledge", "**/__pycache__", "report_v1"],
    )
)
volume = modal.Volume.from_name("cs182-reproduce", create_if_missing=True)
app = modal.App("cs182-reproduce", image=image)


@app.function(gpu="A100-80GB", cpu=8.0, memory=65536, timeout=6 * 3600, volumes={VOLUME: volume})
def reproduce() -> str:
    environment = {**os.environ, "V1_VENV": "/root/venv-v1", "UV_LINK_MODE": "copy"}
    try:
        subprocess.run(
            ["bash", "reproduce/run_all.sh", f"{VOLUME}/out"], cwd="/repo", env=environment, check=True
        )
    finally:
        volume.commit()
    return Path(f"{VOLUME}/out/table1.md").read_text()


@app.local_entrypoint()
def main() -> None:
    print(reproduce.remote())
