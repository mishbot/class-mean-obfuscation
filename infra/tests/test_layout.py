"""Offline checks of the library's folder rules (see the README's Layout section)."""

import ast
import importlib
import unittest
from pathlib import Path

PACKAGES = ("common", "attack", "defense", "evaluation", "provisioning")
INFRA = Path(__file__).resolve().parents[1]


def _imports(path):
    """Yield (top-level name or None for relative, level) for every import in a file."""
    for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name.split(".")[0], 0
        elif isinstance(node, ast.ImportFrom):
            yield (node.module or "").split(".")[0] or None, node.level


class LayoutTest(unittest.TestCase):
    def test_role_packages_depend_only_on_common(self):
        for package in PACKAGES:
            root = Path(importlib.import_module(package).__path__[0])
            allowed = {package} if package == "common" else {package, "common"}
            for path in sorted(root.rglob("*.py")):
                for name, level in _imports(path):
                    with self.subTest(file=f"{package}/{path.relative_to(root)}", name=name, level=level):
                        if level:
                            self.assertEqual(level, 1, "relative imports must stay inside the package")
                            continue
                        self.assertNotIn(name, {"infra", "legacy", "cs182_project"})
                        if name in PACKAGES:
                            self.assertIn(name, allowed)

    def test_infra_no_longer_imports_the_flat_package(self):
        # Catches code from branches that were not rewritten with migrate_layout_imports.py.
        for path in sorted(INFRA.rglob("*.py")):
            if path.name == "migrate_layout_imports.py" or "__pycache__" in path.parts:
                continue
            for name, _ in _imports(path):
                with self.subTest(file=str(path.relative_to(INFRA)), name=name):
                    self.assertNotEqual(name, "cs182_project")


if __name__ == "__main__":
    unittest.main()
