"""Name the runtime image without importing Modal, so local planners can pin it.

A reference is either ``modal-native`` (the image Modal builds from this checkout's
``pyproject.toml`` and ``uv.lock``) or a legacy private ECR image URI. A pinned native
reference, ``modal-native:<digest>``, records the dependency files it was built from, so
an experiment cannot resume on different dependencies.
"""

import hashlib
import os
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
NATIVE = "modal-native"
# Bump when native_image() in _runner.py changes in a way the dependency files do not show.
NATIVE_RECIPE_VERSION = "1"
DEPENDENCY_FILES = ("pyproject.toml", "uv.lock")


def is_native(reference: str) -> bool:
    return reference == NATIVE or reference.startswith(NATIVE + ":")


def native_reference(root: Path = ROOT) -> str:
    """The pinned native reference for the dependency files in ``root``."""
    digest = hashlib.sha256(f"recipe={NATIVE_RECIPE_VERSION}\n".encode())
    for name in DEPENDENCY_FILES:
        data = (root / name).read_bytes()
        digest.update(f"{name}:{len(data)}\n".encode())
        digest.update(data)
    return f"{NATIVE}:{digest.hexdigest()[:32]}"


def registry_match(reference: str) -> re.Match[str]:
    match = re.fullmatch(
        r"\d{12}\.dkr\.ecr\.([a-z0-9-]+)\.amazonaws\.com(?:\.cn)?/"
        r"[a-z0-9][a-z0-9._/-]*(?::[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}|@sha256:[0-9a-f]{64})",
        reference,
    )
    if match is None:
        raise ValueError(
            "Set CS182_MODAL_IMAGE to modal-native, or to a full private ECR image URI with an "
            "immutable tag or digest."
        )
    return match


def pin_native(reference: str, root: Path = ROOT) -> str:
    """Pin a native reference; leave any other reference for the runner to validate."""
    return pin_reference(reference, root) if is_native(reference) else reference


def pin_reference(reference: str = "", root: Path = ROOT) -> str:
    """Resolve an explicit, environment or default reference to a pinned one.

    An empty reference means ``CS182_MODAL_IMAGE``, and an unset variable means the native
    image. A pinned native reference must match the current dependency files.
    """
    reference = reference or os.environ.get("CS182_MODAL_IMAGE", "") or NATIVE
    if not is_native(reference):
        registry_match(reference)
        return reference
    current = native_reference(root)
    if reference not in (NATIVE, current):
        raise ValueError(
            f"The runtime image {reference} was built from different dependency files than this "
            f"checkout ({current}). Check out the matching pyproject.toml and uv.lock to resume."
        )
    return current
