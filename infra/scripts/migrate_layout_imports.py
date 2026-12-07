"""Rewrite imports from the old flat `cs182_project` package to the role packages.

The library moved from `cs182_project/` into `common/`, `attack/`, `defense/`,
`evaluation/` and `provisioning/`. After rebasing a branch onto that change, run
this from the repository root to update the branch's own imports:

    python infra/scripts/migrate_layout_imports.py            # role packages and infra/
    python infra/scripts/migrate_layout_imports.py PATH ...   # specific files or folders

It is idempotent. It stops on a module it does not know, for example a new
module added under `cs182_project/` on your branch: move that file into a role
package, add it to PACKAGES below, and run the script again. Then run
`uv run --locked ruff check --fix .` to re-sort the rewritten imports.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

PACKAGES = {
    "common": (
        "_types",
        "_model_config",
        "model_artifacts",
        "dataset_artifacts",
        "dataset_partition",
        "processed_datasets",
        "qwen_model",
        "inference",
        "activations",
        "report_paths",
    ),
    "attack": (
        "activation_runs",
        "activation_analysis",
        "analysis_jobs",
        "activation_report",
        "activation_comparison",
        "analysis_directions",
        "weight_orthogonalization",
    ),
    "defense": ("training", "training_data", "training_losses", "training_stats"),
    "evaluation": ("refusal_datasets", "refusal_evaluation", "refusal_report", "validation_comparison"),
    "provisioning": ("seeding", "model_import", "builds", "environment"),
}
HOME = {module: package for package, modules in PACKAGES.items() for module in modules}
ROOT = Path(__file__).resolve().parents[2]

RELATIVE = re.compile(r"^(\s*)from \.(\w+) import ", re.M)
BARE = re.compile(r"^([ \t]*)from cs182_project import ([^\n(]+)$", re.M)
DOTTED = re.compile(r"\bcs182_project\.(\w+)")


def _home(module: str, path: Path) -> str:
    if module not in HOME:
        raise SystemExit(f"{path}: unknown cs182_project module {module!r}; add it to PACKAGES.")
    return HOME[module]


def rewrite_package_file(text: str, package: str, path: Path) -> str:
    """Make imports that cross into another role package absolute; keep the rest relative."""

    def replace(match: re.Match[str]) -> str:
        indent, module = match.groups()
        target = _home(module, path)
        return match.group(0) if target == package else f"{indent}from {target}.{module} import "

    return RELATIVE.sub(replace, text)


def rewrite_external_file(text: str, path: Path) -> str:
    """Rewrite `from cs182_project import a, b as c` and dotted `cs182_project.x` names."""

    def bare(match: re.Match[str]) -> str:
        indent, names = match.groups()
        groups: dict[str, list[str]] = {}
        for item in (part.strip() for part in names.split(",")):
            groups.setdefault(_home(item.split()[0], path), []).append(item)
        return "\n".join(f"{indent}from {pkg} import {', '.join(items)}" for pkg, items in groups.items())

    text = BARE.sub(bare, text)
    return DOTTED.sub(lambda match: f"{_home(match.group(1), path)}.{match.group(1)}", text)


def rewrite(path: Path) -> bool:
    relative = path.resolve().relative_to(ROOT)
    if relative.parts[0] == "legacy" or relative == Path(__file__).resolve().relative_to(ROOT):
        return False
    original = path.read_text()
    if relative.parts[0] in PACKAGES:
        updated = rewrite_package_file(original, relative.parts[0], path)
    else:
        updated = rewrite_external_file(original, path)
    if updated != original:
        path.write_text(updated)
        return True
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paths", nargs="*", type=Path)
    args = parser.parse_args()
    targets = args.paths or [ROOT / name for name in (*PACKAGES, "infra")]
    files = sorted(
        file
        for target in targets
        for file in ([target] if target.is_file() else target.rglob("*.py"))
        if "__pycache__" not in file.parts
    )
    changed = [file for file in files if rewrite(file)]
    for file in changed:
        print(f"rewrote {file.resolve().relative_to(ROOT)}")
    print(f"{len(changed)} of {len(files)} files changed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
