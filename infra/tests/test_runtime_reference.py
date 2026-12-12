"""Offline checks of the runtime image reference: native pinning and legacy ECR validation."""

import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

# Load by file: the module needs no Modal SDK, so these tests run without the modal extra.
spec = importlib.util.spec_from_file_location(
    "runtime_reference", Path(__file__).resolve().parents[1] / "modal" / "_reference.py")
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)
ECR = "123456789012.dkr.ecr.us-east-1.amazonaws.com/runtime:dev-test"


class RuntimeReferenceTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / "pyproject.toml").write_text("[project]\nname = 'x'\n")
        (self.root / "uv.lock").write_text("version = 1\n")

    def test_native_reference_changes_only_with_the_dependency_files(self):
        pinned = reference.native_reference(self.root)
        self.assertRegex(pinned, r"^modal-native:[0-9a-f]{32}$")
        self.assertEqual(pinned, reference.native_reference(self.root))
        (self.root / "README.md").write_text("unrelated")
        self.assertEqual(pinned, reference.native_reference(self.root))
        (self.root / "uv.lock").write_text("version = 2\n")
        self.assertNotEqual(pinned, reference.native_reference(self.root))

    def test_default_and_explicit_native_references_pin_to_the_checkout(self):
        pinned = reference.native_reference(self.root)
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(reference.pin_reference("", self.root), pinned)
        with patch.dict(os.environ, {"CS182_MODAL_IMAGE": "modal-native"}):
            self.assertEqual(reference.pin_reference("", self.root), pinned)
        self.assertEqual(reference.pin_reference(pinned, self.root), pinned)
        self.assertEqual(reference.pin_native(pinned, self.root), pinned)

    def test_a_pinned_native_reference_from_other_dependency_files_is_refused(self):
        stale = reference.native_reference(self.root)
        (self.root / "pyproject.toml").write_text("[project]\nname = 'y'\n")
        with self.assertRaisesRegex(ValueError, "different dependency files"):
            reference.pin_reference(stale, self.root)

    def test_legacy_references_must_be_immutable_private_ecr_uris(self):
        self.assertEqual(reference.pin_reference(ECR, self.root), ECR)
        with patch.dict(os.environ, {"CS182_MODAL_IMAGE": ECR}):
            self.assertEqual(reference.pin_reference("", self.root), ECR)
        for value in ["runtime:latest", ECR.split(":")[0], "https://example.com/image"]:
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "CS182_MODAL_IMAGE"):
                reference.pin_reference(value, self.root)
        # The experiment runner leaves non-native references for the runner to validate.
        self.assertEqual(reference.pin_native("image:pinned", self.root), "image:pinned")

    def test_discovery_uses_the_same_native_name(self):
        from provisioning.environment import NATIVE_RUNTIME_IMAGE

        self.assertEqual(NATIVE_RUNTIME_IMAGE, reference.NATIVE)


if __name__ == "__main__":
    unittest.main()
