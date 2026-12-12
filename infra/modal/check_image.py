"""Check the native runtime image in Modal: imports, dependency consistency and the offline tests.

Replaces CodeBuild's test gate for the native image. Run after changing pyproject.toml or uv.lock:

  uv run --locked --extra modal modal run infra/modal/check_image.py
"""

import modal

from infra.modal._reference import ROOT, pin_reference
from infra.modal._runner import LIBRARY_PACKAGES, LOCAL_SOURCE_ROOT, native_image

IGNORE = ["**/__pycache__", "**/out"]
app = modal.App("cs182-check-image")
# Tests also read legacy/ and reproduce/ sources; their outputs are not uploaded.
image = native_image()
for folder in ("infra/tests", "legacy", "reproduce"):
    image = image.add_local_dir(ROOT / folder, f"{LOCAL_SOURCE_ROOT}/{folder}", ignore=IGNORE)


@app.function(image=image, block_network=True, cpu=4, memory=8192, timeout=1800)
def check():
    import importlib
    import os
    import subprocess
    import sys

    for name in ("torch", "transformers", "peft", "pyarrow", "sklearn", "plotly", *LIBRARY_PACKAGES):
        module = importlib.import_module(name)
        if name in LIBRARY_PACKAGES and not module.__file__.startswith(LOCAL_SOURCE_ROOT + "/"):
            raise RuntimeError(f"{name} was imported from {module.__file__}, not the mounted checkout")
    # uv_sync puts its uv binary here; uv venvs have no pip.
    subprocess.run(["/.uv/uv", "pip", "check", "--python", sys.executable], check=True)
    environment = {**os.environ, "PYTHONPATH": LOCAL_SOURCE_ROOT}
    subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "infra/tests"],
                   cwd=LOCAL_SOURCE_ROOT, env=environment, check=True)


@app.local_entrypoint()
def main():
    print(f"Checking {pin_reference('modal-native')}", flush=True)
    check.remote()
    print("The native runtime image passed its checks.", flush=True)
