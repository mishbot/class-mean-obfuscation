"""Offline checks for Modal adapters, credentials, and the persistent cache."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from common import model_artifacts as artifacts
from common import dataset_artifacts as datasets
from test_activations import MemoryS3, dataset_snapshot
from test_model_scripts import FakeS3

MODAL_DIR = Path(__file__).resolve().parents[1] / "modal"
# Load the cache adapter by file so these tests also work in the existing ML
# image with only infra mounted at /test-infra and no Modal SDK installed.
spec = importlib.util.spec_from_file_location("modal_cache_tests", MODAL_DIR / "_cache.py")
cache_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cache_module)
MODAL_AVAILABLE = importlib.util.find_spec("modal") is not None
if MODAL_AVAILABLE:
    from infra.modal import _runner as runner, collect_activations, infer, analyze_activations, seed_model
    from infra.modal._reference import native_reference
    from infra.modal import evaluate_kl, evaluate_refusal
    from infra.modal import experiment_stage, orthogonalize_model, select_direction


@unittest.skipUnless(MODAL_AVAILABLE, "Install the modal extra")
class ModalAnalysisTest(unittest.TestCase):
    def test_worker_deserializes_when_image_has_an_unrelated_analysis_script(self):
        from modal._serialization import deserialize, serialize

        # Match `modal run infra/modal/analyze_activations.py`: the CLI loads
        # the launcher under its basename, rather than its package name.
        spec = importlib.util.spec_from_file_location("analyze_activations", MODAL_DIR / "analyze_activations.py")
        launcher = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"analyze_activations": launcher}):
            spec.loader.exec_module(launcher)
            payload = serialize(launcher.execute_analysis)
            image_script = ModuleType("analyze_activations")
            image_script.__file__ = "/app/analyze_activations.py"
            sys.modules["analyze_activations"] = image_script
            self.assertIs(deserialize(payload, None), runner.execute_analysis)

    def test_cpu_entrypoint_uses_prepared_image_and_forwards_selection(self):
        app = MagicMock()
        app.run.return_value = nullcontext()
        worker = MagicMock()
        app.function.return_value.return_value = worker
        credentials = {"AWS_REGION": "us-east-1"}
        with patch.dict(os.environ, {"CS182_MODAL_IMAGE": "modal-native", "ANALYSIS_URI": "s3://analyses/runs", "CS182_MODAL_DETACH": "1"}), \
                patch.object(analyze_activations, "runtime_image", return_value="prepared") as image, \
                patch.object(analyze_activations, "aws_environment", return_value=credentials), \
                patch.object(analyze_activations.modal, "App", return_value=app), \
                patch.object(analyze_activations.modal.Secret, "from_dict"), \
                patch.object(analyze_activations.modal, "enable_output", return_value=nullcontext()):
            analyze_activations.main(run_s3_uri="s3://activations/runs/fixture", include_adversarial=True)
        image.assert_called_once_with(native_reference())
        options = worker.remote.call_args.args[0]
        self.assertTrue(options['include_adversarial'])
        self.assertEqual(options['output_s3_uri'], 's3://analyses/runs')
        self.assertNotIn('gpu', app.function.call_args.kwargs)
        self.assertEqual(app.function.call_args.kwargs['cpu'], 24)
        self.assertEqual(app.function.call_args.kwargs['memory'], 65536)
        self.assertNotIn('volumes', app.function.call_args.kwargs)
        app.run.assert_called_once_with(detach=True)

    def test_seed_worker_propagates_detach_and_waits_for_result(self):
        app, worker = MagicMock(), MagicMock()
        app.function.return_value.return_value = worker
        app.run.return_value = nullcontext()
        worker.remote.return_value = "s3://models/snapshot"
        for detached in ("0", "1"):
            app.run.reset_mock()
            worker.remote.reset_mock()
            with self.subTest(detached=detached), \
                    patch.dict(os.environ, {"CS182_MODAL_DETACH": detached}), \
                    patch("boto3.Session"), \
                    patch.object(seed_model, "aws_environment", return_value={}), \
                    patch.object(seed_model.modal, "App", return_value=app), \
                    patch.object(seed_model.modal.Secret, "from_dict"), \
                    patch.object(seed_model.modal, "enable_output", return_value=nullcontext()), \
                    patch("sys.stdout", new_callable=io.StringIO) as stdout:
                seed_model.main(bucket="models")
            app.run.assert_called_once_with(detach=detached == "1")
            worker.remote.assert_called_once()
            self.assertEqual(stdout.getvalue(), "s3://models/snapshot\n")

    def test_worker_uses_cpu_python_and_streams_logs(self):
        exists = os.path.exists
        for legacy in (False, True):
            with self.subTest(legacy=legacy), patch('subprocess.run') as run, \
                    patch.object(runner.os.path, 'exists',
                                 side_effect=lambda path: legacy if path == runner.LEGACY_ANALYSIS else exists(path)):
                analyze_activations.execute_analysis(dict(run_s3_uri='s3://activations/runs/fixture',
                                                         folds=5, include_adversarial=True))
            command, environment = run.call_args.args[0], run.call_args.kwargs['env']
            if legacy:
                self.assertEqual(command[:2], ['/app/.venv/bin/python', '/app/analyze_activations.py'])
                self.assertEqual(environment['VIRTUAL_ENV'], '/app/.venv')
            else:
                # The native image runs the mounted checkout's script with its own interpreter.
                self.assertEqual(command[:2], [sys.executable, '/root/infra/scripts/analyze_activations.py'])
                self.assertEqual(environment['PYTHONPATH'].split(os.pathsep)[0], '/root')
            self.assertEqual(command[command.index('--workers') + 1], '24')
            self.assertEqual(environment['OPENBLAS_NUM_THREADS'], '1')
            self.assertIn('--include-adversarial', command)
            self.assertTrue(run.call_args.kwargs['check'])
            self.assertNotIn('capture_output', run.call_args.kwargs)


class SnapshotCacheTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.backing = self.root / "volume"
        self.uri = "s3://models/snapshot"
        self.s3 = FakeS3()
        self.working = self.root / "first"
        self.directory = artifacts.download_model(self.s3, self.uri, self.working / "models")
        self.relative = self.directory.relative_to(self.working)

    def adapter(self, working):
        return cache_module.SnapshotCache(self.backing, working, [("models", self.uri)])

    def test_publish_restore_reuses_downloads_and_does_not_copy_locks(self):
        writes = []
        original = cache_module._atomic_copy

        def record(source, destination):
            writes.append(destination.name)
            return original(source, destination)

        with patch.object(cache_module, "_atomic_copy", side_effect=record):
            self.adapter(self.working).publish()
        self.assertEqual(writes[-1], artifacts.MANIFEST)
        self.assertFalse(list(self.backing.rglob(".download.lock")))
        second = self.root / "second"
        self.adapter(second).restore()
        directory = artifacts.download_model(self.s3, self.uri, second / "models")
        self.assertEqual(len(self.s3.downloads), 4)
        self.assertEqual((directory / "model.safetensors").read_bytes(), b"fixture weights")

    def test_corrupt_or_missing_cached_files_are_repaired_from_s3(self):
        self.adapter(self.working).publish()
        backing = self.backing / self.relative
        (backing / "model.safetensors").write_bytes(b"broken")
        (backing / "tokenizer.json").unlink()
        second = self.root / "second"
        self.adapter(second).restore()
        artifacts.download_model(self.s3, self.uri, second / "models")
        self.assertEqual(len(self.s3.downloads), 6)
        self.adapter(second).publish()
        self.assertEqual((backing / "model.safetensors").read_bytes(), b"fixture weights")

    def test_partial_snapshot_is_not_published_and_orphans_are_ignored(self):
        (self.directory / "model.safetensors").write_bytes(b"broken")
        self.adapter(self.working).publish()
        self.assertFalse((self.backing / self.relative / artifacts.MANIFEST).exists())
        orphan = self.backing / self.relative / "config.json"
        orphan.parent.mkdir(parents=True)
        orphan.write_text("orphan")
        second = self.root / "second"
        self.adapter(second).restore()
        artifacts.download_model(self.s3, self.uri, second / "models")
        self.assertEqual(len(self.s3.downloads), 8)

    def test_interrupted_publication_cannot_publish_manifest(self):
        original = cache_module._atomic_copy
        calls = 0

        def interrupt(source, destination):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise OSError("interrupted copy")
            return original(source, destination)

        with patch.object(cache_module, "_atomic_copy", side_effect=interrupt):
            with self.assertRaisesRegex(OSError, "interrupted"):
                self.adapter(self.working).publish()
        self.assertFalse((self.backing / self.relative / artifacts.MANIFEST).exists())

    def test_concurrent_publication_of_immutable_snapshot(self):
        roots = [self.root / str(index) for index in range(3)]
        for working in roots:
            artifacts.download_model(self.s3, self.uri, working / "models")
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(lambda working: self.adapter(working).publish(), roots))
        restored = self.root / "restored"
        self.adapter(restored).restore()
        count = len(self.s3.downloads)
        artifacts.download_model(self.s3, self.uri, restored / "models")
        self.assertEqual(len(self.s3.downloads), count)
        self.assertFalse(list(self.backing.rglob(".cache-*")))

    def test_s3_manifest_remains_authoritative(self):
        self.adapter(self.working).publish()
        second = self.root / "second"
        self.adapter(second).restore()
        self.s3.manifest["revision"] = "changed"
        with self.assertRaisesRegex(ValueError, "manifest changed"):
            artifacts.download_model(self.s3, self.uri, second / "models")

    def test_model_and_dataset_caches_are_separate_and_both_reusable(self):
        s3 = MemoryS3()
        dataset_snapshot(s3)
        dataset_uri = "s3://datasets/dataset"
        datasets.download_dataset(s3, dataset_uri, self.working / "datasets")
        snapshots = [("models", self.uri), ("datasets", dataset_uri)]
        cache_module.SnapshotCache(self.backing, self.working, snapshots).publish()
        second = self.root / "second"
        cache_module.SnapshotCache(self.backing, second, snapshots).restore()
        datasets.download_dataset(s3, dataset_uri, second / "datasets")
        artifacts.download_model(self.s3, self.uri, second / "models")
        self.assertEqual(len(s3.downloads), 3)
        self.assertEqual(len(self.s3.downloads), 4)

    def test_invalid_cached_manifest_is_ignored_without_following_unsafe_paths(self):
        self.adapter(self.working).publish()
        marker = self.backing / self.relative / artifacts.MANIFEST
        manifest = json.loads(marker.read_bytes())
        manifest["files"][0]["path"] = "../../outside"
        marker.write_text(json.dumps(manifest))
        with self.assertLogs(cache_module.logger, level="WARNING"):
            self.adapter(self.root / "second").restore()
        self.assertFalse((self.root / "second").exists())


@unittest.skipUnless(MODAL_AVAILABLE, "Install the modal extra to test Modal orchestration")
class ModalAdapterTest(unittest.TestCase):
    image = "123456789012.dkr.ecr.us-east-1.amazonaws.com/runtime:dev-test"

    def setUp(self):
        # Default to forwarded keys, whatever the developer's shell selects.
        environment = patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        os.environ.pop("CS182_MODAL_ROLE_ARN", None)

    def session(self, token="temporary-token"):
        session = MagicMock()
        session.region_name = "us-west-2"
        session.get_credentials.return_value.get_frozen_credentials.return_value = SimpleNamespace(
            access_key="test-access", secret_key="test-secret", token=token,
        )
        return session

    def test_forwards_frozen_session_credentials_without_profile_or_extra_environment(self):
        session = self.session()
        values = runner.aws_environment(session)
        self.assertEqual(values, dict(
            AWS_ACCESS_KEY_ID="test-access", AWS_SECRET_ACCESS_KEY="test-secret",
            AWS_SESSION_TOKEN="temporary-token", AWS_REGION="us-west-2", AWS_DEFAULT_REGION="us-west-2",
        ))
        session.get_credentials.return_value.get_frozen_credentials.assert_called_once_with()
        self.assertNotIn("AWS_SESSION_TOKEN", runner.aws_environment(self.session(token=None)))
        session.get_credentials.return_value = None
        with self.assertRaisesRegex(ValueError, "No AWS credentials"):
            runner.aws_environment(session)

    def test_role_arn_replaces_forwarded_keys(self):
        role = "arn:aws:iam::123456789012:role/cs182-cddr-modal-worker"
        session = self.session()
        with patch.dict(os.environ, {"CS182_MODAL_ROLE_ARN": role}):
            self.assertEqual(runner.aws_environment(session), dict(
                AWS_ROLE_ARN=role, AWS_REGION="us-west-2", AWS_DEFAULT_REGION="us-west-2"))
        session.get_credentials.assert_not_called()
        with patch.dict(os.environ, {"CS182_MODAL_ROLE_ARN": "cs182-cddr-modal-worker"}), \
                self.assertRaisesRegex(ValueError, "CS182_MODAL_ROLE_ARN"):
            runner.aws_environment(session)

    def test_worker_assumes_the_role_with_modal_identity_token(self):
        with patch.dict(os.environ, {"AWS_ROLE_ARN": "arn:aws:iam::123456789012:role/worker",
                                     "MODAL_IDENTITY_TOKEN_FILE": "/run/modal/token"}, clear=True):
            runner.configure_aws()
            self.assertEqual(os.environ["AWS_WEB_IDENTITY_TOKEN_FILE"], "/run/modal/token")
            self.assertEqual(os.environ["AWS_ROLE_SESSION_NAME"], "cs182-modal-worker")
        with patch.dict(os.environ, {"AWS_ROLE_ARN": "arn:aws:iam::123456789012:role/worker"}, clear=True), \
                self.assertRaisesRegex(RuntimeError, "identity token"):
            runner.configure_aws()
        # Forwarded keys need no setup.
        with patch.dict(os.environ, {"AWS_ACCESS_KEY_ID": "test-access"}, clear=True):
            runner.configure_aws()
            self.assertNotIn("AWS_WEB_IDENTITY_TOKEN_FILE", os.environ)

    def test_legacy_registry_pull_uses_local_keys_in_role_mode(self):
        image = MagicMock()
        for method in ("entrypoint", "run_commands", "env"):
            getattr(image, method).return_value = image
        role = dict(AWS_ROLE_ARN="arn:aws:iam::123456789012:role/worker", AWS_REGION="us-west-2")
        with patch("boto3.Session", return_value=self.session()), \
                patch.object(runner.modal.Image, "from_registry", return_value=image), \
                patch.object(runner.modal.Secret, "from_dict", return_value="secret") as secret:
            runner.import_runtime_image(self.image, role)
        self.assertEqual(secret.call_args.args[0], dict(
            AWS_ACCESS_KEY_ID="test-access", AWS_SECRET_ACCESS_KEY="test-secret",
            AWS_SESSION_TOKEN="temporary-token", AWS_REGION="us-east-1"))

    def test_preparation_uses_registry_region_without_baking_local_source(self):
        values = runner.aws_environment(self.session())
        image = MagicMock()
        image.entrypoint.return_value = image
        image.run_commands.return_value = image
        image.env.return_value = image
        image.add_local_python_source.return_value = image
        with patch.object(runner.modal.Image, "from_registry", return_value=image) as registry, \
                patch.object(runner.modal.Secret, "from_dict", return_value="secret") as secret:
            self.assertIs(runner.import_runtime_image(self.image, values), image)
        self.assertEqual(secret.call_args.args[0]["AWS_REGION"], "us-east-1")
        self.assertEqual(secret.call_args.args[0]["AWS_SESSION_TOKEN"], "temporary-token")
        registry.assert_called_once_with(self.image, secret="secret")
        image.entrypoint.assert_called_once_with([])
        image.run_commands.assert_called_once_with(
            "/app/.venv/bin/python -m ensurepip --upgrade",
            "/app/.venv/bin/python -I -c 'import inspect, common, attack, defense, evaluation, provisioning, "
            "attack.direction_selection, attack.weight_orthogonalization as w; "
            "assert \"allow_other_model\" in inspect.signature(w.orthogonalize_model).parameters'",
        )
        image.add_local_python_source.assert_not_called()
        for reference in ["", "runtime:latest", self.image.split(":")[0], "https://example.com/image"]:
            with self.subTest(reference=reference), self.assertRaisesRegex(ValueError, "CS182_MODAL_IMAGE"):
                runner.import_runtime_image(reference, values)

    def test_execution_only_references_named_image_without_registry_or_build_steps(self):
        image = MagicMock()
        image.add_local_python_source.return_value = image
        with patch.object(runner.modal.Image, "from_name", return_value=image) as lookup, \
                patch.object(runner.modal.Image, "from_registry") as registry, \
                patch.object(runner.modal.Secret, "from_dict") as secret:
            self.assertIs(runner.runtime_image(self.image), image)
        lookup.assert_called_once_with(runner.modal_image_name(self.image))
        image.add_local_python_source.assert_called_once_with("infra.modal")
        registry.assert_not_called()
        secret.assert_not_called()
        image.build.assert_not_called()
        image.run_commands.assert_not_called()

    def test_prepared_names_are_stable_and_distinguish_ecr_references(self):
        name = runner.modal_image_name(self.image)
        self.assertEqual(name, runner.modal_image_name(self.image))
        self.assertNotEqual(name, runner.modal_image_name(self.image.replace("dev-test", "dev-other")))
        self.assertNotEqual(name, runner.modal_image_name(self.image.replace("123456789012", "999999999999")))
        self.assertNotEqual(name, runner.modal_image_name(self.image.replace("us-east-1", "us-west-2")))

    def test_preparation_publishes_after_success_and_never_after_build_failure(self):
        image = MagicMock()
        image.build.return_value = image
        with patch.object(runner, "import_runtime_image", return_value=image), \
                patch.object(runner.modal, "enable_output", return_value=nullcontext()):
            self.assertEqual(runner.prepare_runtime_image(self.image, {}), runner.modal_image_name(self.image))
        self.assertEqual([call[0] for call in image.mock_calls], ["build", "publish"])
        image.publish.assert_called_once_with(runner.modal_image_name(self.image))
        image.reset_mock()
        image.build.side_effect = RuntimeError("image import failed")
        with patch.object(runner, "import_runtime_image", return_value=image), \
                patch.object(runner.modal, "enable_output", return_value=nullcontext()):
            with self.assertRaisesRegex(RuntimeError, "image import failed"):
                runner.prepare_runtime_image(self.image, {})
        image.publish.assert_not_called()

    def test_sdk_constructs_image_and_function_without_resolving_cloud_objects(self):
        class StopBeforeCloud(Exception):
            pass

        with patch.dict(os.environ, {"CS182_MODAL_IMAGE": self.image}), \
                patch("boto3.Session", return_value=self.session()), \
                patch.object(runner.modal.App, "run", side_effect=StopBeforeCloud):
            with self.assertRaises(StopBeforeCloud):
                runner.run_task("infer", {"device": "auto"})

    def test_worker_configuration_and_failures(self):
        for device in ["cpu", "cuda", "auto"]:
            with self.subTest(device=device):
                app, worker = MagicMock(), MagicMock()
                app.function.return_value.return_value = worker
                app.run.return_value = nullcontext()
                worker.remote.return_value = "response"
                options = {"device": device}
                with patch.dict(os.environ, {"CS182_MODAL_IMAGE": self.image, "CS182_MODAL_DETACH": "1"}), \
                        patch("boto3.Session", return_value=self.session()), \
                        patch.object(runner, "runtime_image", return_value="image"), \
                        patch.object(runner.modal, "App", return_value=app), \
                        patch.object(runner.modal.Volume, "from_name", return_value="volume"), \
                        patch.object(runner.modal, "enable_output", return_value=nullcontext()):
                    self.assertEqual(runner.run_task("infer", options, gpu="L4", timeout=123), "response")
                config = app.function.call_args.kwargs
                self.assertEqual(config["gpu"], None if device == "cpu" else "L4")
                self.assertEqual(config["timeout"], 123)
                self.assertEqual(config["memory"], 16384)
                self.assertEqual(config["cpu"], 2)
                self.assertEqual(config["retries"], 0)
                self.assertFalse(config["include_source"])
                worker.remote.assert_called_once_with("infer", options)
                app.run.assert_called_once_with(detach=True)
        # Without CS182_MODAL_IMAGE the task runs on the native image.
        with patch.dict(os.environ, {}, clear=True), \
                patch("boto3.Session", return_value=self.session()), \
                patch.object(runner, "runtime_image", side_effect=ValueError("stop")) as image:
            with self.assertRaisesRegex(ValueError, "stop"):
                runner.run_task("infer", {"device": "auto"})
        image.assert_called_once_with(native_reference())
        with patch.dict(os.environ, {"CS182_MODAL_IMAGE": "runtime:latest"}):
            with self.assertRaisesRegex(ValueError, "CS182_MODAL_IMAGE"):
                runner.run_task("infer", {"device": "auto"})
        with self.assertRaisesRegex(ValueError, "timeout"):
            runner.run_task("infer", {"device": "auto"}, timeout=0)

    def test_native_workers_accept_library_packages_imported_before_the_task(self):
        # On the native image the mounted checkout is the only copy, so this must not raise.
        with patch.object(runner.os.path, "exists", return_value=False), \
                patch.object(runner.os.path, "isdir", return_value=True), \
                patch.dict(sys.modules, {"common": sys.modules.get("common") or ModuleType("common")}):
            runner._prefer_local_sources()
        with patch.object(runner.os.path, "exists", return_value=True), \
                patch.object(runner.os.path, "isdir", return_value=True), \
                patch.dict(sys.modules, {"common": ModuleType("common")}), \
                self.assertRaisesRegex(RuntimeError, "imported before"):
            runner._prefer_local_sources()

    def test_native_image_installs_locked_dependencies_and_mounts_the_checkout(self):
        image = MagicMock()
        for method in ("apt_install", "uv_sync", "env", "add_local_python_source", "add_local_dir"):
            getattr(image, method).return_value = image
        with patch.object(runner.modal.Image, "debian_slim", return_value=image) as base:
            self.assertIs(runner.native_image(), image)
        base.assert_called_once_with(python_version="3.11")
        image.uv_sync.assert_called_once_with(uv_project_dir=str(runner.ROOT), extras=["runtime", "analysis", "training"],
                                              frozen=True, uv_version="0.10.4")
        image.add_local_python_source.assert_called_once_with(*runner.LIBRARY_PACKAGES, "infra.modal",
                                                              ignore=runner.SOURCE_IGNORE)
        self.assertEqual(image.add_local_dir.call_args.args[1], "/root/infra/scripts")

    def test_native_reference_builds_the_native_image_without_publishing(self):
        image = MagicMock()
        with patch.object(runner, "native_image", return_value=image), \
                patch.object(runner.modal.Image, "from_name") as lookup, \
                patch.object(runner.modal, "enable_output", return_value=nullcontext()):
            self.assertIs(runner.runtime_image("modal-native"), image)
            self.assertEqual(runner.prepare_runtime_image("modal-native", {}), native_reference())
            with self.assertRaisesRegex(ValueError, "different dependency files"):
                runner.runtime_image("modal-native:" + "0" * 32)
        image.build.assert_called_once_with()
        image.publish.assert_not_called()
        lookup.assert_not_called()

    def test_only_local_source_tasks_upload_and_prefer_the_checkout(self):
        class StopBeforeWork(Exception):
            pass

        for task in [*sorted(runner.LOCAL_SOURCE_TASKS), "infer", "collect_activations"]:
            local = task in runner.LOCAL_SOURCE_TASKS
            with self.subTest(task=task):
                app, image = MagicMock(), MagicMock()
                image.add_local_python_source.return_value = image
                app.function.return_value.return_value.remote.return_value = "done"
                app.run.return_value = nullcontext()
                with patch.dict(os.environ, {"CS182_MODAL_IMAGE": self.image}), \
                        patch("boto3.Session", return_value=self.session()), \
                        patch.object(runner, "runtime_image", return_value=image), \
                        patch.object(runner.modal, "App", return_value=app), \
                        patch.object(runner.modal.Volume, "from_name", return_value="volume"), \
                        patch.object(runner.modal, "enable_output", return_value=nullcontext()):
                    self.assertEqual(runner.run_task(task, {"device": "cpu"}), "done")
                self.assertIs(app.function.call_args.kwargs["image"], image)
                if local:
                    image.add_local_python_source.assert_called_once_with(*runner.LIBRARY_PACKAGES)
                else:
                    image.add_local_python_source.assert_not_called()
                # The remote worker must also import the uploaded checkout before the image's copy.
                with patch.object(runner, "_prefer_local_sources") as prefer, \
                        patch.object(runner.logging, "basicConfig", side_effect=StopBeforeWork):
                    with self.assertRaises(StopBeforeWork):
                        runner.execute_task(task, {})
                self.assertEqual(prefer.call_count, int(local))
        # The native image already mounts every library package, for every task.
        for task in sorted(runner.LOCAL_SOURCE_TASKS):
            with self.subTest(task=task, image="native"):
                app, image = MagicMock(), MagicMock()
                app.function.return_value.return_value.remote.return_value = "done"
                app.run.return_value = nullcontext()
                with patch.dict(os.environ, {"CS182_MODAL_IMAGE": "modal-native"}), \
                        patch("boto3.Session", return_value=self.session()), \
                        patch.object(runner, "runtime_image", return_value=image), \
                        patch.object(runner.modal, "App", return_value=app), \
                        patch.object(runner.modal.Volume, "from_name", return_value="volume"), \
                        patch.object(runner.modal, "enable_output", return_value=nullcontext()):
                    self.assertEqual(runner.run_task(task, {"device": "cpu"}), "done")
                image.add_local_python_source.assert_not_called()

    def test_entrypoints_forward_options_and_print_results_once(self):
        with patch.object(infer, "run_task", return_value="answer") as run, \
                patch("sys.stdout", new_callable=io.StringIO) as stdout:
            infer.main("s3://models/snapshot", "hello", gpu="L4")
        self.assertEqual(stdout.getvalue(), "answer\n")
        self.assertEqual(run.call_args.args, ("infer", dict(
            model_s3_uri="s3://models/snapshot", prompt="hello", max_new_tokens=128, device="auto",
        )))
        self.assertEqual(run.call_args.kwargs, {"gpu": "L4", "timeout": 3600})
        with patch.object(collect_activations, "run_task", return_value="s3://results/run/manifest.json") as run, \
                patch("sys.stdout", new_callable=io.StringIO) as stdout:
            collect_activations.main("s3://models/snapshot", "s3://datasets/snapshot", "s3://results/runs", 5,
                                     split="test", seed=7, batch_size=2, max_input_tokens=512, device="cuda")
        self.assertEqual(stdout.getvalue(), "s3://results/run/manifest.json\n")
        self.assertEqual(run.call_args.args, ("collect_activations", dict(
            model_s3_uri="s3://models/snapshot", dataset_s3_uri="s3://datasets/snapshot",
            output_s3_uri="s3://results/runs", sample_size=5, split="test", partition_s3_uri=None, seed=7,
            batch_size=2, max_input_tokens=512, device="cuda", prompt_format="original-qwen-chatml-v1",
        )))

    def test_refusal_entrypoint_requests_gpu_and_passes_device_to_scorer(self):
        app, worker, image = MagicMock(), MagicMock(), MagicMock()
        app.function.return_value.return_value = worker
        app.run.return_value = nullcontext()
        worker.remote.side_effect = runner.execute_task
        models = {
            "original-before-attack": {"uri": "s3://models/original"},
            "fine-tuned-before-attack": {"uri": "s3://models/fine-tuned"},
            "original-after-attack": {"uri": "s3://models/attacked-original"},
            "fine-tuned-after-attack": {"uri": "s3://models/attacked-fine-tuned"},
        }
        selected = {"harmbench": [], "jailbreakbench": []}
        provenance = {"models": models, "benchmarks": {}}
        with tempfile.TemporaryDirectory() as directory, \
                patch("boto3.Session", return_value=self.session()), \
                patch("boto3.client") as client, \
                patch.object(runner, "runtime_image", return_value=image), \
                patch.object(runner.modal, "App", return_value=app), \
                patch.object(runner.modal.Volume, "from_name"), \
                patch.object(runner.modal, "enable_output", return_value=nullcontext()), \
                patch("infra.modal._cache.SnapshotCache") as cache, \
                patch.object(evaluate_refusal, "find_spec", return_value=object()), \
                patch.object(evaluate_refusal, "prepare_evaluation", return_value=(selected, provenance)), \
                patch.object(evaluate_refusal, "write_report") as report, \
                patch("evaluation.refusal_evaluation.score_checkpoints", return_value={}) as score:
            output = Path(directory) / "report"
            evaluate_refusal.main(
                "s3://models/original", "s3://datasets/harmbench", "s3://datasets/jailbreakbench",
                fine_tuned_model="s3://models/fine-tuned",
                original_after_attack_model="s3://models/attacked-original",
                fine_tuned_after_attack_model="s3://models/attacked-fine-tuned",
                output=str(output), runtime_image=self.image, gpu="L4",
            )
        self.assertEqual(app.function.call_args.kwargs["gpu"], "L4")
        self.assertEqual(score.call_args.args, (client.return_value,))
        self.assertEqual(score.call_args.kwargs["device"], "cuda")
        self.assertEqual(score.call_args.kwargs["models"], models)
        self.assertEqual(score.call_args.kwargs["selected"], selected)
        self.assertEqual(cache.call_args.args[2], [("models", model["uri"]) for model in models.values()])
        report.assert_called_once_with(output, provenance, {})

    def test_local_source_tasks_import_the_uploaded_checkout_first(self):
        with tempfile.TemporaryDirectory() as directory:
            for name in runner.LIBRARY_PACKAGES:
                os.mkdir(os.path.join(directory, name))
            path = ["/app/.venv/lib/python3.11/site-packages"]
            # The legacy image, recognized by its analysis script (any existing file here).
            legacy = patch.object(runner, "LEGACY_ANALYSIS", __file__)
            legacy.start()
            self.addCleanup(legacy.stop)
            with patch.object(runner, "LOCAL_SOURCE_ROOT", directory), \
                    patch.object(sys, "path", list(path)), \
                    patch.dict(sys.modules, {}, clear=False):
                for name in runner.LIBRARY_PACKAGES:
                    sys.modules.pop(name, None)
                runner._prefer_local_sources()
                self.assertEqual(sys.path, [directory, *path])
                sys.modules["evaluation"] = ModuleType("evaluation")
                with self.assertRaisesRegex(RuntimeError, "imported before"):
                    runner._prefer_local_sources()
            with patch.object(runner, "LOCAL_SOURCE_ROOT", os.path.join(directory, "missing")), \
                    patch.object(sys, "path", list(path)):
                runner._prefer_local_sources()
                self.assertEqual(sys.path, path)
        self.assertEqual(runner.LOCAL_SOURCE_TASKS, {
            "collect_activations", "compare_validation_outputs", "evaluate_capability", "evaluate_kl",
            "evaluate_refusal", "orthogonalize_model", "select_direction",
        })

    def test_kl_entrypoint_runs_scorer_on_gpu_and_writes_report(self):
        app, worker, image = MagicMock(), MagicMock(), MagicMock()
        app.function.return_value.return_value = worker
        app.run.return_value = nullcontext()
        worker.remote.side_effect = runner.execute_task
        models = {
            "original": {"uri": "s3://models/original"},
            "fine-tuned": {"uri": "s3://models/fine-tuned"},
        }
        prompts = [{"source_row_index": 3, "prompt": "benign"}]
        provenance = {"models": models, "prompts": {"count": 1, "eligible": 4}}
        summary = {"results": {"kl_per_token": {"estimate": 0.01, "ci95": [0.0, 0.02]}}}
        with tempfile.TemporaryDirectory() as directory, \
                patch("boto3.Session", return_value=self.session()), \
                patch("boto3.client") as client, \
                patch.object(runner, "runtime_image", return_value=image), \
                patch.object(runner.modal, "App", return_value=app), \
                patch.object(runner.modal.Volume, "from_name"), \
                patch.object(runner.modal, "enable_output", return_value=nullcontext()), \
                patch("infra.modal._cache.SnapshotCache") as cache, \
                patch.object(evaluate_kl, "prepare_kl_evaluation", return_value=(prompts, provenance)) as prepare, \
                patch.object(evaluate_kl, "write_kl_report", return_value=summary) as report, \
                patch("evaluation.kl_evaluation.score_kl", return_value={"records": []}) as score, \
                patch("sys.stdout", new_callable=io.StringIO):
            output = Path(directory) / "report"
            evaluate_kl.main(
                "s3://models/original", "s3://models/fine-tuned", dataset="s3://datasets/corpus",
                output=str(output), runtime_image=self.image, gpu="L4", max_prompts=50,
            )
        self.assertEqual(prepare.call_args.kwargs["dataset_uri"], "s3://datasets/corpus")
        self.assertEqual(prepare.call_args.kwargs["max_prompts"], 50)
        self.assertIsNone(prepare.call_args.kwargs["partition"])
        self.assertEqual(app.function.call_args.kwargs["gpu"], "L4")
        image.add_local_python_source.assert_called_once()
        self.assertEqual(cache.call_args.args[2], [("models", m["uri"]) for m in models.values()])
        self.assertEqual(score.call_args.args, (client.return_value,))
        self.assertEqual(score.call_args.kwargs["models"], models)
        self.assertEqual(score.call_args.kwargs["prompts"], prompts)
        self.assertEqual(score.call_args.kwargs["device"], "cuda")
        self.assertEqual(score.call_args.kwargs["max_new_tokens"], 128)
        report.assert_called_once_with(output, provenance, {"records": []}, prompts)

    def test_refusal_entrypoint_accepts_legacy_model_flag_and_rejects_conflicts(self):
        args = ("s3://models/original", "s3://datasets/harmbench", "s3://datasets/jailbreakbench")
        after_attack = {
            "original_after_attack_model": "s3://models/attacked-original",
            "fine_tuned_after_attack_model": "s3://models/attacked-fine-tuned",
        }
        with patch("boto3.Session"), \
                patch.object(evaluate_refusal, "prepare_evaluation", return_value=({}, {})) as prepare, \
                patch("sys.stdout", new_callable=io.StringIO):
            with self.assertRaisesRegex(ValueError, "--original-after-attack-model"):
                evaluate_refusal.main(*args, fine_tuned_model="s3://models/fine-tuned", preflight_only=True)
            evaluate_refusal.main(*args, defended_model="s3://models/fine-tuned",
                                  preflight_only=True, **after_attack)
            legacy_models = prepare.call_args.args[1]
            self.assertEqual(legacy_models, {
                "original-before-attack": args[0],
                "fine-tuned-before-attack": "s3://models/fine-tuned",
                "original-after-attack": after_attack["original_after_attack_model"],
                "fine-tuned-after-attack": after_attack["fine_tuned_after_attack_model"],
            })
            evaluate_refusal.main(*args, fine_tuned_model="s3://models/fine-tuned",
                                  preflight_only=True, **after_attack)
            self.assertEqual(prepare.call_args.args[1], legacy_models)
            with self.assertRaisesRegex(ValueError, "Conflicting values"):
                evaluate_refusal.main(
                    *args, fine_tuned_model="s3://models/other",
                    defended_model="s3://models/fine-tuned", preflight_only=True,
                )
            self.assertEqual(prepare.call_count, 2)

    def test_invalid_inputs_do_not_start_remote_work_and_remote_errors_propagate(self):
        with patch.object(infer, "run_task") as run:
            for kwargs in [{"prompt": " "}, {"max_new_tokens": 0}, {"device": "invalid"}]:
                with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                    infer.main(**(dict(model_s3_uri="s3://models/snapshot", prompt="hello") | kwargs))
            run.assert_not_called()
        options = dict(model_s3_uri="s3://models/snapshot", dataset_s3_uri="s3://datasets/snapshot",
                       output_s3_uri="s3://results/runs", sample_size=2)
        with patch.object(collect_activations, "run_task") as run:
            for kwargs in [{"sample_size": 1}, {"split": "invalid"}, {"output_s3_uri": "invalid"},
                           {"batch_size": 0}, {"max_input_tokens": 0}, {"device": "invalid"},
                           {"prompt_format": "invalid"}]:
                with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                    collect_activations.main(**(options | kwargs))
            run.assert_not_called()
        with patch.object(infer, "run_task", side_effect=RuntimeError("remote failure")), \
                patch("sys.stdout", new_callable=io.StringIO) as stdout:
            with self.assertRaisesRegex(RuntimeError, "remote failure"):
                infer.main("s3://models/snapshot", "hello")
            self.assertEqual(stdout.getvalue(), "")

    def test_attack_entrypoint_takes_exactly_one_direction_source(self):
        with patch.object(orthogonalize_model, "run_task", return_value="s3://models/edited") as run, \
                patch("sys.stdout", new_callable=io.StringIO) as stdout:
            orthogonalize_model.main("s3://models/source", selection_s3_uri="s3://analyses/runs/selections/m/s",
                                     rhat="arditi_selection")
            orthogonalize_model.main("s3://models/source", analysis_s3_uri="s3://analyses/runs/r/a")
        self.assertEqual(stdout.getvalue(), "s3://models/edited\ns3://models/edited\n")
        self.assertEqual(run.call_args_list[0].args, ("orthogonalize_model", dict(
            model_s3_uri="s3://models/source", selection_s3_uri="s3://analyses/runs/selections/m/s",
            rhat="arditi_selection", device="auto")))
        self.assertEqual(run.call_args_list[1].args[1], dict(
            model_s3_uri="s3://models/source", analysis_s3_uri="s3://analyses/runs/r/a",
            rhat="diff_of_means_max_f1", device="auto"))
        with patch.object(orthogonalize_model, "run_task") as run:
            for sources in [{}, dict(analysis_s3_uri="s3://a/b", selection_s3_uri="s3://c/d")]:
                with self.subTest(sources=sources), self.assertRaisesRegex(ValueError, "exactly one"):
                    orthogonalize_model.main("s3://models/source", **sources)
            run.assert_not_called()

    def test_attack_entrypoint_forwards_transfer_only_when_requested(self):
        with patch.object(orthogonalize_model, "run_task", return_value="s3://models/edited") as run, \
                patch("sys.stdout", new_callable=io.StringIO):
            orthogonalize_model.main("s3://models/fine-tuned", analysis_s3_uri="s3://analyses/runs/original/a",
                                     allow_other_model=True)
            orthogonalize_model.main("s3://models/fine-tuned", analysis_s3_uri="s3://analyses/runs/original/a")
        self.assertTrue(run.call_args_list[0].args[1]["allow_other_model"])
        self.assertNotIn("allow_other_model", run.call_args_list[1].args[1])

    def test_selection_entrypoint_forwards_options_and_defaults_output_to_analysis_root(self):
        with patch.object(select_direction, "run_task", return_value="s3://analyses/runs/selections/m/s/manifest.json") as run, \
                patch.dict(os.environ, {"ANALYSIS_URI": "s3://analyses/runs"}), \
                patch("sys.stdout", new_callable=io.StringIO) as stdout:
            select_direction.main("s3://models/source", "s3://datasets/data", prompt_format="qwen-chatml-no-system-v1")
        self.assertEqual(stdout.getvalue(), "s3://analyses/runs/selections/m/s/manifest.json\n")
        task, options = run.call_args.args
        self.assertEqual(task, "select_direction")
        self.assertEqual(options, dict(
            model_s3_uri="s3://models/source", dataset_s3_uri="s3://datasets/data", output_s3_uri="s3://analyses/runs",
            partition_s3_uri=None, sample_size=256, validation_sample_size=64, seed=0, batch_size=32,
            max_input_tokens=2048, include_final_residual=True, prompt_format="qwen-chatml-no-system-v1",
            device="auto"))
        with patch.object(select_direction, "run_task") as run, patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, "ANALYSIS_URI"):
                select_direction.main("s3://models/source", "s3://datasets/data")
            run.assert_not_called()

    def test_selection_stage_gets_a_gpu_and_the_snapshot_cache(self):
        app = MagicMock()
        request = dict(task="select_direction", runtime_image=self.image, options=dict(device="auto"))
        with patch.object(experiment_stage, "runtime_image", return_value="image"), \
                patch.object(experiment_stage.modal, "App", return_value=app), \
                patch.object(experiment_stage.modal.Volume, "from_name", return_value="volume"), \
                patch.object(experiment_stage.modal.Secret, "from_dict", return_value="secret"):
            experiment_stage.create_worker(request, {}, prepare_image=False)
        config = app.function.call_args.kwargs
        self.assertEqual(config["gpu"], "T4")
        self.assertIn("volumes", config)

    def test_cli_help_loads_without_image_or_credentials(self):
        environment = {key: value for key, value in os.environ.items()
                       if not key.startswith(("AWS_", "MODAL_TOKEN_", "CS182_MODAL_"))}
        environment["AWS_EC2_METADATA_DISABLED"] = "true"
        for script in ["infer.py", "collect_activations.py", "select_direction.py", "orthogonalize_model.py"]:
            result = subprocess.run([sys.executable, "-m", "modal", "run", str(MODAL_DIR / script), "--help"],
                                    capture_output=True, text=True, env=environment)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("--model-s3-uri", result.stdout)
            self.assertIn("--gpu", result.stdout)

    def test_remote_worker_commits_cache_on_success_and_failure_without_printing_result(self):
        options = dict(model_s3_uri="s3://models/snapshot", prompt="hello", max_new_tokens=10, device="cuda")
        for failure in [False, True]:
            with self.subTest(failure=failure), \
                    patch("boto3.client", return_value="s3"), \
                    patch("infra.modal._cache.SnapshotCache") as cache, \
                    patch.object(runner.modal.Volume, "from_name") as volume, \
                    patch("common.model_artifacts.download_model", return_value="/model"), \
                    patch("common.inference.generate", return_value="answer") as generate, \
                    patch.object(runner.logging, "basicConfig"), \
                    patch("sys.stdout", new_callable=io.StringIO) as stdout:
                if failure:
                    generate.side_effect = RuntimeError("GPU failed")
                    with self.assertRaisesRegex(RuntimeError, "GPU failed"):
                        runner.execute_task("infer", options)
                else:
                    self.assertEqual(runner.execute_task("infer", options), "answer")
                cache.return_value.restore.assert_called_once_with()
                cache.return_value.publish.assert_called_once_with()
                volume.return_value.commit.assert_called_once_with()
                generate.assert_called_once_with("/model", "hello", 10, "cuda")
                self.assertEqual(stdout.getvalue(), "")

    def test_remote_collection_preserves_result_when_cache_publication_fails(self):
        options = dict(model_s3_uri="s3://models/snapshot", dataset_s3_uri="s3://datasets/snapshot",
                       output_s3_uri="s3://results/runs", sample_size=4, device="auto")
        with patch("boto3.client", return_value="s3"), \
                patch("infra.modal._cache.SnapshotCache") as cache, \
                patch.object(runner.modal.Volume, "from_name") as volume, \
                patch.object(runner.logging, "basicConfig"), \
                patch("common.activations.collect", return_value="s3://results/run/manifest.json") as collect:
            cache.return_value.publish.side_effect = OSError("Volume unavailable")
            with self.assertLogs(runner.logger, level="WARNING"):
                self.assertEqual(runner.execute_task("collect_activations", options),
                                 "s3://results/run/manifest.json")
            self.assertEqual(collect.call_args.args, ("s3",))
            self.assertEqual({key: value for key, value in collect.call_args.kwargs.items() if key != "cache_dir"},
                             options)
            self.assertEqual(cache.call_args.args[2], [("models", options["model_s3_uri"]),
                                                      ("datasets", options["dataset_s3_uri"])])
            volume.return_value.commit.assert_not_called()


if __name__ == "__main__":
    unittest.main()
