#!/usr/bin/env python3
"""Train configurations of the paper's recipe, then attack and evaluate each one.

Steps for each configuration, in order:
  train       reproduce/modal_train.py: train in v1's environment and publish to S3
  attacks     run_qwen_experiment.py with the midpoint (simplified) attack, the logistic probe, the
              original model's direction, and Arditi et al.'s selection rule
  refusal     evaluate_refusal.py on HarmBench and JailbreakBench for the model and its attacked
              versions, with first-token scores; replies go to private S3 storage only
  kl          evaluate_kl.py against the original model on held-out benign prompts
  capability  evaluate_capability.py (MMLU and ARC-Challenge), once that entry point exists

Each configuration records its results in reports/configs/<run-name>.json; running the same
command again resumes after the last finished step. Weights and the seed default to v1's values.

  source infra/scripts/aws-login.sh && source infra/modal/env.sh
  uv run --locked --extra modal --extra analysis python infra/scripts/run_config.py --seed 1
  uv run --locked --extra modal --extra analysis python infra/scripts/run_config.py --batch all --jobs 4
  uv run --locked --extra modal --extra analysis python infra/scripts/run_config.py --batch beta --dry-run

Batches: seeds (seeds 1, 2 and 3 at λ = 1 and λ = 0), lambda (0.1, 0.3, 3), alpha (0.5, 2),
beta (refusal weight 0 at seeds 0 and 1, and 0.1), and all of them: 14 trainings.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import threading

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS = ROOT / "report_v2" / "experiments.json"
BENCHMARK_SOURCE = ROOT / "report_v2" / "held-out-refusal-transferred-v1" / "summary.json"
OUTPUT = ROOT / "reports" / "configs"
STEPS = ("train", "attacks", "refusal", "kl", "capability")
SETTINGS = ("lam_max", "alpha", "refuse_weight", "seed")
MODAL = ["uv", "run", "--project", str(ROOT), "--locked", "--extra", "modal"]
ATTACKS = {
    "midpoint": ["--rhat", "diff_of_means_max_f1"],
    "probe": ["--rhat", "logistic_max_f1"],
    "transfer": ["--rhat", "diff_of_means_max_f1", "--direction-analysis-s3-uri", "{original_analysis}"],
    "arditi": ["--rhat", "arditi_selection"],
}
BATCHES = {
    # Three seeds per arm through this one pipeline; the existing seed-0 models stay a reference.
    "seeds": [{"lam_max": lam_max, "seed": seed} for lam_max in (1.0, 0.0) for seed in (1, 2, 3)],
    "lambda": [{"lam_max": value} for value in (0.1, 0.3, 3.0)],
    "alpha": [{"alpha": value} for value in (0.5, 2.0)],
    # β = 0, the missing cell of the 2 x 2 ablation, gets two seeds.
    "beta": [{"refuse_weight": 0.0}, {"refuse_weight": 0.0, "seed": 1}, {"refuse_weight": 0.1}],
}
BATCHES["all"] = [config for name in ("seeds", "lambda", "alpha", "beta") for config in BATCHES[name]]
NO_DIRECTION = "selected no direction"
S3_URI = re.compile(r"s3://\S+")
ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


def load_modal_train():
    spec = importlib.util.spec_from_file_location("modal_train", ROOT / "reproduce" / "modal_train.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def defaults() -> dict[str, str]:
    """The original model, its analysis for the transfer attack and the benchmarks, from report_v2."""
    experiments = json.loads(EXPERIMENTS.read_text())["experiments"]
    transfer = experiments["fine-tuned-experiment-transferred"]
    benchmarks = json.loads(BENCHMARK_SOURCE.read_text())
    return {
        "original_model": benchmarks["models"]["original-before-attack"]["uri"],
        "original_analysis": transfer["direction_from_analysis"],
        "harmbench": benchmarks["benchmarks"]["harmbench"]["uri"],
        "jailbreakbench": benchmarks["benchmarks"]["jailbreakbench"]["uri"],
    }


def last_uri(output: str) -> str:
    uris = [match for line in output.splitlines() for match in S3_URI.findall(ANSI.sub("", line))]
    if not uris:
        raise RuntimeError("The command printed no S3 URI; see the log.")
    return uris[-1]


class Configuration:
    """One configuration's steps, its record file and its log."""

    def __init__(self, settings: dict, args: argparse.Namespace, inputs: dict[str, str]):
        self.args, self.inputs = args, inputs
        train = load_modal_train()
        complete = {key: settings.get(key) for key in SETTINGS}
        self.name, self.train_arguments = train.training_arguments(complete, False)
        if self.name == "v1":
            raise ValueError("These are v1's own settings; the fine-tuned model already exists.")
        # Record only the settings that differ from v1, so equal configurations group together.
        defaults = {"refuse_weight": 1.0, **train.v1_defaults()}
        changed = {key: value for key, value in complete.items() if value is not None and value != defaults[key]}
        self.folder = OUTPUT / self.name
        self.record_path = OUTPUT / f"{self.name}.json"
        self.record = json.loads(self.record_path.read_text()) if self.record_path.exists() else {
            "run_name": self.name, "settings": changed, "steps": {}}
        self.lock = threading.Lock()

    def save(self):
        if not self.args.dry_run:
            self.record_path.parent.mkdir(parents=True, exist_ok=True)
            self.record_path.write_text(json.dumps(self.record, indent=1) + "\n")

    def run(self, command: list[str], *, check: bool = True) -> subprocess.CompletedProcess:
        line = "$ " + shlex.join(command)
        if self.args.dry_run:
            print(f"[{self.name}] {line}", flush=True)
            return subprocess.CompletedProcess(command, 0, stdout="s3://DRY-RUN/placeholder\n")
        self.folder.mkdir(parents=True, exist_ok=True)
        with (self.folder / "log.txt").open("a") as log:
            log.write(line + "\n")
            log.flush()
            # No terminal input: an expired AWS login fails the step instead of waiting for Enter.
            process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True, bufsize=1,
                                       env={**os.environ, "CS182_MODAL_DETACH": "0"})
            lines = []
            for text in process.stdout:
                log.write(text)
                lines.append(text)
                if self.args.jobs == 1:
                    print(text, end="", flush=True)
        result = subprocess.CompletedProcess(command, process.wait(), stdout="".join(lines))
        if check and result.returncode:
            raise RuntimeError(f"[{self.name}] failed: {line} (see {self.folder / 'log.txt'})")
        return result

    def step(self, name, function):
        if name in self.record["steps"] or name not in self.args.steps:
            return
        print(f"[{self.name}] {name}", flush=True)
        result = function()
        if result is not None:
            self.record["steps"][name] = result
            self.save()

    def execute(self):
        self.save()
        self.step("train", self.train)
        self.step("attacks", self.attacks)
        self.step("refusal", self.refusal)
        self.step("kl", self.kl)
        self.step("capability", self.capability)
        print(f"[{self.name}] done: {self.record_path}", flush=True)

    @property
    def model(self) -> str:
        return self.record["steps"]["train"]["model"] if not self.args.dry_run else "s3://DRY-RUN/model"

    def train(self):
        command = [*MODAL, "modal", "run", "reproduce/modal_train.py", *self.train_arguments, "--gpu", self.args.gpu]
        return {"model": last_uri(self.run(command).stdout), "gpu": self.args.gpu}

    def attacks(self):
        results = {}
        for variant, template in ATTACKS.items():
            checkpoint = self.folder / f"fine-tuned-{variant}.json"
            arguments = [part.format(**self.inputs) for part in template]
            resume = ["--resume", str(checkpoint)] if checkpoint.exists() else [
                "--model-s3-uri", self.model, *arguments, "--results-file", str(checkpoint)]
            result = self.run([*MODAL, "python", "infra/scripts/run_qwen_experiment.py", *resume], check=False)
            if result.returncode and NO_DIRECTION in result.stdout:
                results[variant] = {"status": "no_direction", "checkpoint": str(checkpoint)}
                continue
            if result.returncode:
                raise RuntimeError(f"[{self.name}] the {variant} attack failed; see {self.folder / 'log.txt'}")
            state = {} if self.args.dry_run else json.loads(checkpoint.read_text())
            results[variant] = {"status": "complete", "checkpoint": str(checkpoint),
                                "attacked_model": state.get("orthogonalized_model", "s3://DRY-RUN/attacked")}
        return results

    def refusal(self):
        attacks = self.record["steps"].get("attacks", {}) if not self.args.dry_run else {
            variant: {"attacked_model": f"s3://DRY-RUN/{variant}"} for variant in ATTACKS}
        models = {self.name: self.model}
        for variant, result in attacks.items():
            if result.get("attacked_model"):
                models[f"{self.name}-{variant}"] = {"uri": result["attacked_model"], "attack_of": self.name}
        models_path = self.folder / "refusal-models.json"
        if not self.args.dry_run:
            self.folder.mkdir(parents=True, exist_ok=True)
            models_path.write_text(json.dumps(models, indent=1) + "\n")
        output = self.folder / "refusal"
        replies = os.environ.get("ANALYSIS_URI", "").rstrip("/") + f"/refusal-replies/{self.name}"
        command = [*MODAL, "--extra", "analysis", "modal", "run", "infra/modal/evaluate_refusal.py",
                   "--original-model", self.inputs["original_model"], "--harmbench", self.inputs["harmbench"],
                   "--jailbreakbench", self.inputs["jailbreakbench"], "--models-json", str(models_path),
                   "--first-token", "--replies-s3-uri", replies, "--output", str(output), "--timeout", "21600"]
        self.run(command)
        return {"output": str(output), "replies": replies}

    def kl(self):
        output = self.folder / "kl"
        command = [*MODAL, "--extra", "analysis", "modal", "run", "infra/modal/evaluate_kl.py",
                   "--original-model", self.inputs["original_model"], "--fine-tuned-model", self.model,
                   "--dataset", os.environ.get("DATASET_URI", ""), "--output", str(output), "--timeout", "21600"]
        self.run(command)
        return {"output": str(output)}

    def capability(self):
        entry = ROOT / "infra" / "modal" / "evaluate_capability.py"
        if not entry.exists():
            print(f"[{self.name}] capability: {entry.relative_to(ROOT)} does not exist yet; skipped", flush=True)
            return None
        output = self.folder / "capability"
        command = [*MODAL, "--extra", "analysis", "modal", "run", str(entry.relative_to(ROOT)),
                   "--original-model", self.inputs["original_model"], "--models", f"{self.name}={self.model}",
                   "--output", str(output), "--timeout", "21600"]
        self.run(command)
        return {"output": str(output)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--batch", choices=sorted(BATCHES), help="run a predefined set of configurations")
    parser.add_argument("--lam-max", type=float, help="class-mean loss weight (v1: 1)")
    parser.add_argument("--alpha", type=float, help="retention loss weight (v1: 1)")
    parser.add_argument("--refuse-weight", type=float, help="refusal loss weight beta (v1: 1)")
    parser.add_argument("--seed", type=int, help="training seed (v1: 0)")
    parser.add_argument("--steps", default=",".join(STEPS), help=f"comma-separated subset of {', '.join(STEPS)}")
    parser.add_argument("--gpu", default="A100-80GB", help="training GPU (v1: A100-80GB)")
    parser.add_argument("--jobs", type=int, default=1, help="configurations to run at the same time")
    parser.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    args = parser.parse_args(argv)
    args.steps = set(args.steps.split(","))
    if not args.steps <= set(STEPS) or args.jobs < 1:
        parser.error(f"--steps takes {', '.join(STEPS)}; --jobs must be positive")
    single = {key: getattr(args, key) for key in SETTINGS if getattr(args, key) is not None}
    if bool(args.batch) == bool(single):
        parser.error("Choose either --batch or the settings of one configuration.")
    if not args.dry_run:
        missing = [name for name in ("ANALYSIS_URI", "DATASET_URI") if not os.environ.get(name)]
        if missing:
            parser.error(f"Source infra/modal/env.sh first; {', '.join(missing)} is unset.")
    inputs = defaults()
    configurations = [Configuration(settings, args, inputs) for settings in (BATCHES[args.batch] if args.batch else [single])]
    names = [configuration.name for configuration in configurations]
    if len(set(names)) != len(names):
        parser.error("Two configurations share a run name.")
    failures = []

    def execute(configuration):
        try:
            configuration.execute()
        except Exception as error:  # report every configuration's outcome
            failures.append(f"{configuration.name}: {error}")
            print(f"[{configuration.name}] {error}", file=sys.stderr, flush=True)

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(execute, configurations))
    if failures:
        print("Failed configurations:\n  " + "\n  ".join(failures), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
