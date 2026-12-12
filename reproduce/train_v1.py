"""Train the paper's fine-tuned model (v1) with the original training code in legacy/v1/.

Run it from the repository root with the training environment's Python
(reproduce/requirements-v1.txt, Python 3.11), after `reproduce.py data`:

    reproduce/out/venv-v1/bin/python reproduce/train_v1.py

The defaults are v1's configuration (legacy/v1/config.py: 1500 steps, LoRA rank 32, k = 4, ...)
and v1's data splits (rebuilt and checked by the data stage). The legacy code runs unchanged;
this wrapper only
  - points it at the pinned model files instead of downloading from ModelScope,
  - adds a wall-clock timestamp to every line of metrics.jsonl,
  - saves which prompts the run trained on (training_prompts.json) and its runtime (runtime.json).

Outputs, in reproduce/out/train/v1/: metrics.jsonl (losses every 20 steps, evaluations every
250), summary.json, LoRA checkpoints, merged/ (full fp16 weights for the attack), runtime.json and
training_prompts.json.

--lam-max 0 trains the control without the obfuscation loss, --alpha and --refuse-weight change the
retention and refusal loss weights, --seed changes the training seed, and --dry-run runs 20 steps.
Such runs go to their own folders (v1-lambda0, v1-seed1, v1-beta0, v1-dry-run), so they never replace
v1. Rerunning skips a finished run, and redoes only the export if that failed.

A finished run also writes merged/training/: training.json (kind "legacy_v1": configuration,
environment, and the two training pools with their hashes), the pools themselves, summary.json,
metrics.jsonl and training_prompts.json. They travel with the weights when the model is published,
so the held-out evaluations can exclude the training prompts without extra inputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import sys
import time
import types
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
LEGACY = REPO / "legacy" / "v1"
PINS: dict[str, Any] = json.loads((HERE / "pins.json").read_text())
# The same value as evaluation.refusal_evaluation.LEGACY_TRAINING_KIND; this script runs in v1's
# environment, which cannot import the repository's packages.
TRAINING_KIND = "legacy_v1"
TRAINING_POOLS = ("harmful_train.json", "harmless_train.json")
# Settings this wrapper may change, with v1's value for those that legacy/v1/config.py lacks.
SETTINGS = ("lam_max", "alpha", "refuse_weight", "seed")
EXTRA_DEFAULTS = {"refuse_weight": 1.0}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1 << 22):
            digest.update(chunk)
    return digest.hexdigest()


def check_inputs(model_dir: Path, data_dir: Path, pinned_model: bool) -> None:
    for name, digest in PINS["v1_splits"]["files"].items():
        if not (data_dir / name).is_file() or sha256(data_dir / name) != digest:
            raise SystemExit(f"{data_dir / name} is missing or differs from v1's split; run `reproduce.py data`.")
    if not pinned_model:
        print(f"Using the base model in {model_dir}; its files are not checked against the pins.")
        return
    for entry in PINS["model"]["files"]:
        path = model_dir / entry["path"]
        if not path.is_file() or path.stat().st_size != entry["size"]:
            raise SystemExit(f"{path} is missing or incomplete; run `reproduce.py data`.")


def load_legacy(model_dir: Path) -> Any:
    """Import legacy/v1's trainer with the model location fixed to model_dir."""
    modelscope = types.ModuleType("modelscope")

    def snapshot_download(*_args: Any, **_kwargs: Any) -> str:
        raise RuntimeError("train_v1.py uses the pinned model files; nothing is downloaded.")

    modelscope.snapshot_download = snapshot_download  # type: ignore[attr-defined]
    sys.modules["modelscope"] = modelscope
    sys.path.insert(0, str(LEGACY))
    from common import models  # legacy/v1/common
    from defense import train  # legacy/v1/defense

    def model_path(_model_id: str | None = None) -> str:
        return str(model_dir)

    models.model_path = model_path
    train.model_path = model_path
    return train


def environment() -> dict[str, Any]:
    import peft
    import torch
    import transformers

    info: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
    }
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
    return info


def requested_settings(args: argparse.Namespace, defaults: dict[str, Any] | None = None) -> dict[str, Any]:
    """The settings this run changes from v1's configuration (legacy/v1/config.py)."""
    if defaults is None:
        import config  # legacy/v1/config.py, importable after load_legacy

        defaults = config.DEFENSE_CFG
    defaults = {**EXTRA_DEFAULTS, **defaults}
    overrides: dict[str, Any] = {}
    for key in SETTINGS:
        value = getattr(args, key, None)
        if value is not None and value != defaults[key]:
            overrides[key] = value
    return overrides


def default_run_name(dry_run: bool, overrides: dict[str, Any]) -> str:
    """v1 for the paper's configuration; any other run gets a folder of its own."""
    parts = ["v1"]
    if "seed" in overrides:
        parts.append(f"seed{overrides['seed']}")
    for key, label in (("lam_max", "lambda"), ("alpha", "alpha"), ("refuse_weight", "beta")):
        if key in overrides:
            parts.append(f"{label}{overrides[key]:g}")
    if dry_run:
        parts.append("dry-run")
    return "-".join(parts)


def check_gpu(allow_fp32: bool) -> None:
    """v1 was trained in bfloat16 on an A100; stop before a run that cannot match it."""
    import torch

    if not torch.cuda.is_available():
        raise SystemExit(
            "Training needs an NVIDIA GPU (v1 used one A100 80GB). Use reproduce/modal_run.py, "
            "or pass --dry-run for a 20-step check."
        )
    try:
        torch.ones(1, device="cuda").add_(1)
        torch.cuda.synchronize()
    except RuntimeError as error:
        raise SystemExit(
            f"PyTorch {torch.__version__} cannot run on {torch.cuda.get_device_name(0)} ({error}). "
            "Use a GPU from the Volta to Hopper generations, or reproduce/modal_run.py."
        ) from error
    if not torch.cuda.is_bf16_supported() and not allow_fp32:
        raise SystemExit(
            f"{torch.cuda.get_device_name(0)} has no bfloat16 support, so the trainer would switch to "
            "float32 and train a different model from v1. Use an Ampere or newer GPU (A100, A10, L4, "
            "H100), or pass --allow-fp32 to train in float32 anyway."
        )


def merged_digests(run_dir: Path) -> dict[str, str]:
    return {path.name: sha256(path) for path in sorted((run_dir / "merged").glob("*.safetensors"))}


def write_training_record(run_dir: Path, runtime: dict[str, Any], data_dir: Path) -> None:
    """Put the run's provenance and training pools in merged/training/, to publish with the weights."""
    folder = run_dir / "merged" / "training"
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir()
    pools = {}
    for name in TRAINING_POOLS:
        shutil.copyfile(data_dir / name, folder / name)
        pools[name] = {"path": f"training/{name}", "sha256": sha256(folder / name),
                       "row_count": len(json.loads((folder / name).read_text()))}
    for name in ("summary.json", "metrics.jsonl", "training_prompts.json"):
        if (run_dir / name).is_file():
            shutil.copyfile(run_dir / name, folder / name)
    record = {"kind": TRAINING_KIND, "run_name": run_dir.name, "pools": pools,
              **{key: runtime.get(key) for key in ("config", "overrides", "dry_run", "environment", "started_at",
                                                   "finished_at", "duration_seconds", "merged_weights_sha256")}}
    (folder / "training.json").write_text(json.dumps(record, indent=1) + "\n")


def finish(run_dir: Path, runtime: dict[str, Any], data_dir: Path) -> None:
    """Record the run's status; a failed export of the merged weights stops the pipeline."""
    summary = json.loads((run_dir / "summary.json").read_text())
    exported = "error" not in summary.get("merged", {}) and any((run_dir / "merged").glob("*.safetensors"))
    runtime["status"] = "complete" if exported else "export_failed"
    runtime["merged_weights_sha256"] = merged_digests(run_dir) if exported else {}
    if exported:
        write_training_record(run_dir, runtime, data_dir)
    (run_dir / "runtime.json").write_text(json.dumps(runtime, indent=1) + "\n")
    if not exported:
        raise SystemExit(
            f"Training finished, but exporting the merged weights failed: {summary.get('merged')}. "
            "Run train_v1.py again with the same options to redo only the export."
        )


def export(run_dir: Path, runtime: dict[str, Any], data_dir: Path) -> None:
    """Redo the merged export from the saved LoRA adapter, as legacy/v1/modal_app.py::export does."""
    from defense.export import export_from_adapter  # legacy/v1/defense/export.py

    shutil.rmtree(run_dir / "merged", ignore_errors=True)
    start = time.perf_counter()
    difference = export_from_adapter(str(run_dir))
    summary_path = run_dir / "summary.json"
    summary = json.loads(summary_path.read_text())
    summary["merged"] = {"path": str(run_dir / "merged"), "max_logit_diff_vs_adapter": round(difference, 5)}
    summary_path.write_text(json.dumps(summary, indent=2))
    runtime["export_retry_seconds"] = round(time.perf_counter() - start, 1)
    finish(run_dir, runtime, data_dir)


def run(args: argparse.Namespace, train: Any, overrides: dict[str, Any]) -> Path:
    import config  # legacy/v1/config.py

    run_dir = args.out / "train" / args.run_name
    cfg = dict(config.DEFENSE_CFG)
    if args.dry_run:
        cfg.update(config.DRY_RUN_CFG)
    cfg.update(overrides, data_dir=str(args.out / "data" / "v1"), out_dir=str(run_dir))

    original_append = train._append

    def append(path: str, record: dict[str, Any]) -> None:
        original_append(path, {**record, "wall_time": time.time()})

    calls: list[tuple[list[str], list[str]]] = []
    original_generate = train.generate

    def generate(model: Any, tok: Any, instructions: list[str], **kwargs: Any) -> list[str]:
        responses = original_generate(model, tok, instructions, **kwargs)
        calls.append((list(instructions), responses))
        return responses

    train._append = append
    train.generate = generate
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "runtime.json").unlink(missing_ok=True)
    started = datetime.now(timezone.utc)
    start = time.perf_counter()
    train.train(cfg)
    duration = time.perf_counter() - start

    # The trainer's first two generate calls produce its targets: refusals for every harmful
    # training prompt (kept when they contain a refusal phrase), then the harmless sample's replies.
    (harmful, refusals), (harmless, _) = calls[0], calls[1]
    prompts = {
        "harmful": [{"prompt": p, "kept": bool(train.is_refusal(r))} for p, r in zip(harmful, refusals)],
        "harmless": harmless,
    }
    (run_dir / "training_prompts.json").write_text(json.dumps(prompts, indent=1) + "\n")
    runtime = {
        "started_at": started.isoformat(),
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "duration_seconds": round(duration, 1),
        "config": {key: value for key, value in cfg.items() if key not in ("data_dir", "out_dir")},
        "overrides": overrides,
        "dry_run": args.dry_run,
        "model_dir": str(args.model_dir),
        "environment": environment(),
    }
    finish(run_dir, runtime, args.out / "data" / "v1")
    print(f"Training finished in {duration / 60:.1f} minutes; outputs in {run_dir}/")
    return run_dir


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=HERE / "out", help="the data stage's output directory")
    parser.add_argument(
        "--run-name",
        help="output folder under <out>/train/ (default: v1 for v1's settings, otherwise e.g. v1-seed1, v1-lambda0, v1-dry-run)",
    )
    parser.add_argument("--model-dir", type=Path, help="base model (default: <out>/models/Qwen-1_8B-Chat)")
    parser.add_argument("--lam-max", type=float, help="maximum obfuscation weight (v1: 1.0; 0 = control)")
    parser.add_argument("--alpha", type=float, help="retention loss weight (v1: 1.0)")
    parser.add_argument("--refuse-weight", type=float, help="refusal loss weight beta (v1: 1.0; 0 drops the refusal loss)")
    parser.add_argument("--seed", type=int, help="training seed (v1: 0)")
    parser.add_argument("--dry-run", action="store_true", help="20-step check of the whole loop; also runs on CPU")
    parser.add_argument("--allow-fp32", action="store_true", help="train on a GPU without bfloat16 (differs from v1)")
    parser.add_argument("--force", action="store_true", help="retrain even if this run finished before")
    args = parser.parse_args(argv)
    args.out = args.out.resolve()
    pinned = (args.out / "models" / PINS["model"]["name"]).resolve()
    args.model_dir = (args.model_dir or pinned).resolve()
    train = load_legacy(args.model_dir)
    overrides = requested_settings(args)
    changed = bool(overrides) or args.dry_run
    if args.run_name is None:
        args.run_name = default_run_name(args.dry_run, overrides)
    elif args.run_name == "v1" and changed:
        raise SystemExit("The run name v1 is kept for v1's own settings; choose another --run-name.")
    run_dir = args.out / "train" / args.run_name
    if (run_dir / "runtime.json").is_file() and not args.force:
        runtime = json.loads((run_dir / "runtime.json").read_text())
        if runtime.get("dry_run") != args.dry_run or runtime.get("overrides") != overrides:
            raise SystemExit(
                f"{run_dir} was trained with other settings (dry run: {runtime.get('dry_run')}, "
                f"changes: {runtime.get('overrides')}). Pass --force to retrain it, or choose another --run-name."
            )
        if runtime.get("status") == "complete":
            print(f"{run_dir} already finished training; pass --force to retrain.")
            return
        if runtime.get("status") == "export_failed":
            print(f"Redoing the merged export for {run_dir}.")
            export(run_dir, runtime, args.out / "data" / "v1")
            return
    check_inputs(args.model_dir, args.out / "data" / "v1", args.model_dir == pinned)
    if not args.dry_run:
        check_gpu(args.allow_fp32)
    run(args, train, overrides)


if __name__ == "__main__":
    main()
