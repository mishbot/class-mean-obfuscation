"""Offline checks of the configuration launcher: run names, commands, resuming and attack results."""

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
MODAL_AVAILABLE = importlib.util.find_spec("modal") is not None


def load():
    spec = importlib.util.spec_from_file_location("run_config", ROOT / "infra" / "scripts" / "run_config.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@unittest.skipUnless(MODAL_AVAILABLE, "Install the modal extra")
class LauncherTest(unittest.TestCase):
    def setUp(self):
        self.launcher = load()
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        patcher = patch.object(self.launcher, "OUTPUT", Path(temporary.name))
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_batches_name_every_configuration_once(self):
        configurations = self.launcher.BATCHES["all"]
        self.assertEqual(len(configurations), 14)
        train = self.launcher.load_modal_train()
        names = [train.training_arguments({**dict.fromkeys(("lam_max", "alpha", "refuse_weight", "seed")), **c},
                                          False)[0] for c in configurations]
        self.assertEqual(len(set(names)), 14)
        self.assertIn("v1-seed3-lambda0", names)
        self.assertIn("v1-seed3", names)
        self.assertIn("v1-beta0", names)
        self.assertIn("v1-seed1-beta0", names)

    def test_dry_run_prints_each_step_without_writing(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(self.launcher.main(["--refuse-weight", "0", "--dry-run"]), 0)
        text = output.getvalue()
        self.assertIn("modal run reproduce/modal_train.py --refuse-weight 0 --gpu A100-80GB", text)
        self.assertEqual(text.count("run_qwen_experiment.py"), 4)
        self.assertIn("--direction-analysis-s3-uri", text)
        self.assertIn("--models-json", text)
        self.assertFalse(list(self.launcher.OUTPUT.iterdir()))

    def test_resume_skips_finished_steps_and_keeps_no_direction_results(self):
        args = self.launcher.main.__globals__["argparse"].Namespace(
            dry_run=False, jobs=2, steps={"attacks", "refusal"}, gpu="A100-80GB")
        inputs = {"original_model": "s3://m/original", "original_analysis": "s3://a/original",
                  "harmbench": "s3://d/hb", "jailbreakbench": "s3://d/jbb"}
        configuration = self.launcher.Configuration({"seed": 1, "lam_max": 1.0}, args, inputs)
        # v1's own values are not recorded, so batch and single runs group together.
        self.assertEqual(configuration.record["settings"], {"seed": 1})
        configuration.record["steps"]["train"] = {"model": "s3://m/seed1"}
        commands = []

        def run(command, check=True):
            commands.append(command)
            if any(part.endswith("run_qwen_experiment.py") for part in command):
                checkpoint = Path(command[command.index("--results-file") + 1])
                if "arditi_selection" in command:
                    return subprocess.CompletedProcess(command, 1, stdout="Rule arditi_selection selected no direction")
                checkpoint.parent.mkdir(parents=True, exist_ok=True)
                checkpoint.write_text(json.dumps({"orthogonalized_model": f"s3://m/{checkpoint.stem}"}))
            return subprocess.CompletedProcess(command, 0, stdout="")

        with patch.object(configuration, "run", side_effect=run), patch.dict("os.environ", {"ANALYSIS_URI": "s3://a/runs"}):
            configuration.execute()
        steps = configuration.record["steps"]
        self.assertEqual(steps["attacks"]["arditi"]["status"], "no_direction")
        models = json.loads((configuration.folder / "refusal-models.json").read_text())
        self.assertEqual(models["v1-seed1-probe"], {"uri": "s3://m/fine-tuned-probe", "attack_of": "v1-seed1"})
        self.assertNotIn("v1-seed1-arditi", models)
        self.assertIn("s3://a/runs/refusal-replies/v1-seed1", commands[-1])
        # A second run resumes from the record and repeats nothing.
        commands.clear()
        again = self.launcher.Configuration({"seed": 1}, args, inputs)
        with patch.object(again, "run", side_effect=run):
            again.execute()
        self.assertEqual(commands, [])


if __name__ == "__main__":
    unittest.main()


class SummaryTest(unittest.TestCase):
    def test_seeds_are_averaged_and_missing_steps_are_skipped(self):
        spec = importlib.util.spec_from_file_location("summarize_runs", ROOT / "infra" / "scripts" / "summarize_runs.py")
        summary = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(summary)
        with tempfile.TemporaryDirectory() as directory:
            records = []
            for seed, kl in ((1, 0.01), (2, 0.03)):
                folder = Path(directory) / f"v1-seed{seed}"
                (folder / "kl").mkdir(parents=True)
                (folder / "kl" / "summary.json").write_text(json.dumps({"results": {"kl_per_token": {"estimate": kl}}}))
                records.append({"run_name": f"v1-seed{seed}", "settings": {"lam_max": None, "seed": seed},
                                "steps": {"train": {"model": "s3://m"}, "kl": {"output": str(folder / "kl")}}})
            records.append({"run_name": "v1-beta0", "settings": {"refuse_weight": 0.0, "seed": None},
                            "steps": {"train": {"model": "s3://m"}}})
            grouped = summary.group(summary.summarize(records, None))
        self.assertEqual(grouped["v1 settings"]["runs"], ["v1-seed1", "v1-seed2"])
        kl = grouped["v1 settings"]["fields"]["kl_per_token"]
        self.assertAlmostEqual(kl["mean"], 0.02)
        self.assertEqual(kl["n"], 2)
        self.assertNotIn("kl_per_token", grouped["refuse_weight=0"]["fields"])
        self.assertIn("| refuse_weight=0 | v1-beta0 |", summary.markdown(grouped))
