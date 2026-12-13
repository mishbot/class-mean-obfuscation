"""Shared Modal image, credentials, execution, and cache configuration.

The default runtime is the native image: Modal builds it from this checkout's
pyproject.toml and uv.lock, and mounts the library packages at start-up, so every task
runs the checkout's code. A legacy ECR image URI in CS182_MODAL_IMAGE selects the old
CodeBuild image instead, for example to resume an experiment that started on it.
"""

import hashlib
import logging
import os
import re
import sys
import tempfile

import modal

from infra.modal._aws import ACCESS_KEYS, aws_environment, configure_aws, frozen_aws_environment
from infra.modal._reference import ROOT, is_native, pin_reference, registry_match

CACHE_VOLUME = "cs182-project-cache"
CACHE_MOUNT = "/snapshot-cache"
# Top-level library packages mounted in the native image; uploaded for local-source tasks on
# the legacy image.
LIBRARY_PACKAGES = ("common", "attack", "defense", "evaluation", "provisioning")
# The native image: the same Python minor version, uv version and extras as the legacy Dockerfile.
PYTHON_VERSION = "3.11"
UV_VERSION = "0.10.4"
RUNTIME_EXTRAS = ("runtime", "analysis", "training")
SOURCE_IGNORE = ["**/__pycache__", "**/*.pyc"]
# Legacy image only: fail image preparation, not a GPU task, on images built before the package
# split, before the direction-selection code that experiment stages may import, or before
# direction transfer.
LAYOUT_PROBE = (
    f"/app/.venv/bin/python -I -c 'import inspect, {', '.join(LIBRARY_PACKAGES)}, "
    "attack.direction_selection, attack.weight_orthogonalization as w; "
    "assert \"allow_other_model\" in inspect.signature(w.orthogonalize_model).parameters'"
)
logger = logging.getLogger(__name__)
# Legacy image only. Bump when the import/adaptation recipe changes, so old prepared images
# cannot silently stand in for the new recipe. ECR references must be immutable.
# v2: images must contain the five top-level library packages; v3: and attack.direction_selection;
# v4: and orthogonalize_model's allow_other_model option.
IMAGE_ADAPTER_VERSION = "v4"
# Legacy image only: standalone tasks that run the caller's checkout of the library rather than
# the copy installed in the image. On the native image every task runs the checkout.
LOCAL_SOURCE_TASKS = frozenset({
    "collect_activations", "compare_validation_outputs", "evaluate_capability", "evaluate_kl",
    "evaluate_refusal", "orthogonalize_model", "select_direction",
})
# Modal mounts local Python sources here; on the legacy image it is behind site-packages.
LOCAL_SOURCE_ROOT = "/root"
# Where the legacy image keeps its virtual environment and analysis script.
LEGACY_PYTHON = "/app/.venv/bin/python"
LEGACY_ANALYSIS = "/app/analyze_activations.py"


_registry_match = registry_match


def native_image():
    """The runtime built from this checkout's lock file; library code is mounted at start-up.

    Modal caches the dependency layer, so it rebuilds only when pyproject.toml or uv.lock
    changes. Code edits never need a rebuild.
    """
    return (
        modal.Image.debian_slim(python_version=PYTHON_VERSION)
        .apt_install("libgomp1")
        .uv_sync(uv_project_dir=str(ROOT), extras=list(RUNTIME_EXTRAS), frozen=True, uv_version=UV_VERSION)
        .env({"HF_HUB_DISABLE_TELEMETRY": "1", "TOKENIZERS_PARALLELISM": "false"})
        # Every file, not only Python: common/third_party holds LICENSE and NOTICE package data.
        .add_local_python_source(*LIBRARY_PACKAGES, "infra.modal", ignore=SOURCE_IGNORE)
        .add_local_dir(ROOT / "infra" / "scripts", f"{LOCAL_SOURCE_ROOT}/infra/scripts", ignore=SOURCE_IGNORE)
    )


def modal_image_name(reference: str) -> str:
    """Map one immutable legacy ECR reference to a stable, account-specific Modal name."""
    _registry_match(reference)
    digest = hashlib.sha256(reference.encode()).hexdigest()[:32]
    return f"cs182-runtime-{IMAGE_ADAPTER_VERSION}:{digest}"


def import_runtime_image(reference, credentials):
    """Import/adapt a legacy ECR image only during explicit preparation, without local sources."""
    match = _registry_match(reference)
    if "AWS_ACCESS_KEY_ID" not in credentials:
        # Worker credentials name an OIDC role; the registry pull still uses local keys.
        import boto3

        credentials = frozen_aws_environment(boto3.Session())
    # The registry can be in a different region from the S3 runtime configuration.
    registry_keys = {key: value for key, value in credentials.items() if key in ACCESS_KEYS}
    registry_keys["AWS_REGION"] = match[1]
    return (
        modal.Image.from_registry(reference, secret=modal.Secret.from_dict(registry_keys))
        .entrypoint([])
        .run_commands("/app/.venv/bin/python -m ensurepip --upgrade", LAYOUT_PROBE)
        .env({"VIRTUAL_ENV": "/app/.venv"})
    )


def prepare_runtime_image(reference, credentials):
    """Build the native image, or publish a legacy one after its import and adaptation succeed."""
    if is_native(reference):
        pinned = pin_reference(reference)
        logger.info("Building the native runtime image %s", pinned)
        with modal.enable_output():
            native_image().build()
        return pinned
    name = modal_image_name(reference)
    logger.info("Preparing %s from %s", name, reference)
    with modal.enable_output():
        image = import_runtime_image(reference, credentials).build()
        image.publish(name)
    return name


def runtime_image(reference):
    """The native image, or an already prepared legacy one; execution never imports from ECR."""
    if is_native(reference):
        pin_reference(reference)  # refuse a pinned reference from other dependency files
        return native_image()
    return modal.Image.from_name(modal_image_name(reference)).add_local_python_source("infra.modal")


def analysis_command():
    """The analysis interpreter, script and extra environment for the image in use."""
    if os.path.exists(LEGACY_ANALYSIS):
        # Avoid leaking the parent's venv selection into the subprocess's libraries.
        return [LEGACY_PYTHON, LEGACY_ANALYSIS], {"VIRTUAL_ENV": "/app/.venv"}
    # The native image mounts the checkout's scripts and packages under LOCAL_SOURCE_ROOT.
    path = os.pathsep.join(filter(None, [LOCAL_SOURCE_ROOT, os.environ.get("PYTHONPATH")]))
    return [sys.executable, f"{LOCAL_SOURCE_ROOT}/infra/scripts/analyze_activations.py"], {"PYTHONPATH": path}


def execute_analysis(options, *, capture_result=False):
    """Use the image's CPU analysis environment; inherit stdout/stderr for Modal streaming."""
    # Keep the worker in the uploaded package: a CLI file loaded by basename
    # would collide with the legacy image's unrelated /app/analyze_activations.py.
    import subprocess

    configure_aws()
    with tempfile.TemporaryDirectory(prefix="cs182-cpu-analysis-") as directory:
        command, extra_environment = analysis_command()
        command = [*command, "--output-dir", directory]
        options = {"workers": 24, "threads_per_worker": 1, **options}
        for key, value in options.items():
            if value is None or value == "":
                continue
            if isinstance(value, bool):
                if value:
                    command.append("--" + key.replace("_", "-"))
            else:
                command.extend(["--" + key.replace("_", "-"), str(value)])
        environment = {**os.environ, **extra_environment}
        for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                         "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
            environment[variable] = str(options["threads_per_worker"])
        if not capture_result:
            subprocess.run(command, check=True, env=environment)
            return None
        process = subprocess.Popen(command, env=environment, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, bufsize=1)
        result = None
        for line in process.stdout:
            print(line, end="", flush=True)
            candidate = line.strip()
            if re.fullmatch(r"s3://[^\s]+/report\.html", candidate):
                result = candidate
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, command)
        if result is None:
            raise RuntimeError("Analysis succeeded but printed no report S3 URI")
        return result


def _prefer_local_sources():
    """Legacy image only: put the uploaded checkout ahead of the installed library.

    The native image installs no library copy; its only copy is the mounted checkout, which
    worker modules such as infra.modal._experiment may already have imported.
    """
    import sys

    if not os.path.exists(LEGACY_ANALYSIS):
        return
    if all(os.path.isdir(os.path.join(LOCAL_SOURCE_ROOT, name)) for name in LIBRARY_PACKAGES):
        if any(name in sys.modules for name in LIBRARY_PACKAGES):
            raise RuntimeError("The installed library was imported before the uploaded sources.")
        sys.path.insert(0, LOCAL_SOURCE_ROOT)


def execute_task(task, options):
    """Remote worker: use the image's library and persist only input snapshots."""
    import boto3

    configure_aws()
    if task in LOCAL_SOURCE_TASKS:
        _prefer_local_sources()
    from infra.modal._cache import SnapshotCache

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if task in {"evaluate_refusal", "evaluate_kl"}:
        snapshots = [("models", model["uri"]) for model in options["models"].values()]
    elif task == "evaluate_capability":
        snapshots = [("models", model["s3_uri"]) for model in options["models"].values()]
    else:
        snapshots = [("models", options["model_s3_uri"])]
    if task in {"collect_activations", "compare_validation_outputs", "select_direction"}:
        snapshots.append(("datasets", options["dataset_s3_uri"]))
    elif task not in {"infer", "orthogonalize_model", "evaluate_refusal", "evaluate_kl", "evaluate_capability"}:
        raise ValueError(f"Unknown task: {task}")
    if task == "compare_validation_outputs":
        snapshots.append(("models", options["orthogonalized_model_s3_uri"]))
    volume = modal.Volume.from_name(CACHE_VOLUME)
    s3 = boto3.client("s3")
    with tempfile.TemporaryDirectory(prefix="cs182-snapshots-") as working:
        cache = SnapshotCache(CACHE_MOUNT, working, snapshots)
        try:
            cache.restore()
        except OSError:
            logger.warning("Could not restore the snapshot cache; fetching from S3", exc_info=True)
        try:
            if task == "infer":
                from common.inference import generate
                from common.model_artifacts import download_model

                directory = download_model(s3, options["model_s3_uri"], f"{working}/models")
                return generate(directory, options["prompt"], options["max_new_tokens"], options["device"])
            if task == "orthogonalize_model":
                from attack.weight_orthogonalization import orthogonalize_model

                return orthogonalize_model(s3, cache_dir=working, **options)
            if task == "select_direction":
                from attack.direction_selection import select_direction

                return select_direction(s3, cache_dir=working, **options)
            if task == "compare_validation_outputs":
                from evaluation.validation_comparison import compare_validation_outputs

                comparison_options = {key: value for key, value in options.items() if key != "device"}
                return compare_validation_outputs(s3, cache_dir=working, **comparison_options)
            if task == "evaluate_refusal":
                from evaluation.refusal_evaluation import score_checkpoints

                return score_checkpoints(s3, cache_dir=working, **options)
            if task == "evaluate_kl":
                from evaluation.kl_evaluation import score_kl

                return score_kl(s3, cache_dir=working, **options)
            if task == "evaluate_capability":
                from evaluation.capability import score_checkpoints as score_capability

                return score_capability(s3, cache_dir=working, **options)
            from common.activations import collect

            return collect(s3, cache_dir=working, **options)
        finally:
            try:
                cache.publish()
                volume.commit()
            except Exception:
                # Caching is optional; don't hide a task failure or invalidate an
                # activation run whose completion manifest already reached S3.
                logger.warning("Could not persist the snapshot cache", exc_info=True)


def run_task(task, options, *, gpu="T4", timeout=3600, reference=None, region=None):
    """Create an ephemeral GPU App after the local CLI has validated its inputs."""
    import boto3

    if not 1 <= timeout <= 86400:
        raise ValueError("--timeout must be between 1 and 86400 seconds")
    reference = pin_reference(reference or "")
    session = boto3.Session(region_name=region) if region else boto3.Session()
    credentials = aws_environment(session)
    image = runtime_image(reference)
    if task in LOCAL_SOURCE_TASKS and not is_native(reference):
        image = image.add_local_python_source(*LIBRARY_PACKAGES)
    volume = modal.Volume.from_name(CACHE_VOLUME, create_if_missing=True, version=2)
    volumes = {CACHE_MOUNT: volume}
    worker_app = modal.App(f"cs182-project-{task.replace('_', '-')}")
    worker = worker_app.function(
        image=image,
        secrets=[modal.Secret.from_dict(credentials)],
        volumes=volumes,
        gpu=None if options["device"] == "cpu" else gpu,
        cpu=2,
        memory=16384,
        timeout=timeout,
        retries=0,
        serialized=True,
        include_source=False,
    )(execute_task)
    # The outer `modal run` entrypoint supplies output for this nested worker App.
    try:
        # CLI --detach applies to the outer app, so propagate it to this worker.
        with modal.enable_output(), worker_app.run(detach=os.environ.get("CS182_MODAL_DETACH") == "1"):
            return worker.remote(task, options)
    except modal.exception.NotFoundError as error:
        if is_native(reference):
            raise
        raise RuntimeError(
            f"Could not start with prepared image {modal_image_name(reference)}: {error}. "
            "Check the Modal environment and run "
            "`uv run --extra modal python -m infra.modal.prepare_image` before running GPU tasks."
        ) from error
