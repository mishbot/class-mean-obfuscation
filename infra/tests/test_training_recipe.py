"""Offline checks of the paper's training recipe: run settings, β, training records and their use."""

import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import unittest
from argparse import Namespace

from common.model_artifacts import MANIFEST
from test_activations import MemoryS3

REPO = Path(__file__).resolve().parents[2]
LEGACY = REPO / "legacy" / "v1"
ML_AVAILABLE = all(importlib.util.find_spec(name) for name in ["torch", "transformers", "peft"])


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


train_v1 = load("train_v1_tests", REPO / "reproduce" / "train_v1.py")


def v1_defaults():
    tree = ast.parse((LEGACY / "config.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "DEFENSE_CFG" for t in node.targets):
            return {keyword.arg: ast.literal_eval(keyword.value) for keyword in node.value.keywords}
    raise AssertionError("no DEFENSE_CFG")


class RunSettingsTest(unittest.TestCase):
    def settings(self, **values):
        return Namespace(**{key: values.get(key) for key in train_v1.SETTINGS})

    def test_only_changed_settings_name_the_run(self):
        defaults = v1_defaults()
        cases = [
            ({}, "v1"),
            ({"lam_max": 1.0, "alpha": 1.0, "refuse_weight": 1.0, "seed": 0}, "v1"),
            ({"seed": 1}, "v1-seed1"),
            ({"seed": 2, "lam_max": 0.0}, "v1-seed2-lambda0"),
            ({"refuse_weight": 0.0}, "v1-beta0"),
            ({"alpha": 0.5, "refuse_weight": 0.1}, "v1-alpha0.5-beta0.1"),
            ({"lam_max": 3.0}, "v1-lambda3"),
        ]
        for values, name in cases:
            with self.subTest(values=values):
                overrides = train_v1.requested_settings(self.settings(**values), defaults)
                self.assertEqual(train_v1.default_run_name(False, overrides), name)
        overrides = train_v1.requested_settings(self.settings(refuse_weight=0.0), defaults)
        self.assertEqual(overrides, {"refuse_weight": 0.0})
        self.assertEqual(train_v1.default_run_name(True, {}), "v1-dry-run")

    def test_library_constants_match_the_recipe(self):
        from defense import UNOBFUSCATED_LAYERS
        from evaluation.refusal_evaluation import LEGACY_TRAINING_FILES, LEGACY_TRAINING_KIND

        self.assertEqual(UNOBFUSCATED_LAYERS, v1_defaults()["k"])
        publish = load("publish_trained_tests", REPO / "reproduce" / "publish_trained.py")
        self.assertEqual(train_v1.TRAINING_KIND, LEGACY_TRAINING_KIND)
        self.assertEqual(publish.LEGACY_TRAINING_KIND, LEGACY_TRAINING_KIND)
        self.assertEqual(train_v1.TRAINING_POOLS, LEGACY_TRAINING_FILES)


class TrainingRecordTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.run_dir = self.root / "train" / "v1-beta0"
        (self.run_dir / "merged").mkdir(parents=True)
        (self.run_dir / "merged" / "model.safetensors").write_bytes(b"weights")
        (self.run_dir / "summary.json").write_text(json.dumps({"merged": {"path": "merged"}}))
        (self.run_dir / "metrics.jsonl").write_text("{}\n")
        self.data_dir = self.root / "data" / "v1"
        self.data_dir.mkdir(parents=True)
        (self.data_dir / "harmful_train.json").write_text(json.dumps([{"instruction": "Harmful one"}]))
        (self.data_dir / "harmless_train.json").write_text(json.dumps(["Benign one", "Benign two"]))

    def test_finish_writes_the_record_and_pools_next_to_the_weights(self):
        runtime = {"config": {"refuse_weight": 0.0}, "overrides": {"refuse_weight": 0.0}, "dry_run": False,
                   "environment": {"torch": "2.2.2"}}
        train_v1.finish(self.run_dir, runtime, self.data_dir)
        folder = self.run_dir / "merged" / "training"
        record = json.loads((folder / "training.json").read_text())
        self.assertEqual(record["kind"], "legacy_v1")
        self.assertEqual(record["run_name"], "v1-beta0")
        self.assertEqual(record["overrides"], {"refuse_weight": 0.0})
        self.assertEqual(record["merged_weights_sha256"],
                         {"model.safetensors": hashlib.sha256(b"weights").hexdigest()})
        for name, rows in (("harmful_train.json", 1), ("harmless_train.json", 2)):
            self.assertEqual(record["pools"][name], {
                "path": f"training/{name}", "row_count": rows,
                "sha256": hashlib.sha256((self.data_dir / name).read_bytes()).hexdigest(),
            })
        self.assertTrue((folder / "summary.json").is_file() and (folder / "metrics.jsonl").is_file())
        self.assertEqual(json.loads((self.run_dir / "runtime.json").read_text())["status"], "complete")

    def test_evaluation_reads_the_pools_from_a_published_snapshot(self):
        from evaluation.refusal_evaluation import pin_models

        train_v1.finish(self.run_dir, {"config": {}, "overrides": {}, "dry_run": False}, self.data_dir)
        record = json.loads((self.run_dir / "merged" / "training" / "training.json").read_text())
        s3 = MemoryS3()
        files = [{"path": path, "size": 1, "sha256": "0" * 64}
                 for path in ("config.json", "tokenizer_config.json", "tokenizer.json", "model.safetensors")]
        for name, pool in record["pools"].items():
            data = (self.run_dir / "merged" / pool["path"]).read_bytes()
            s3.objects[("models", f"trained/{pool['path']}")] = data
            files.append({"path": pool["path"], "size": len(data), "sha256": hashlib.sha256(data).hexdigest()})
        s3.objects[("models", f"original/{MANIFEST}")] = json.dumps(
            {"schema_version": 1, "files": files[:4], "artifact_kind": "upstream_model"}).encode()
        trained = {"schema_version": 1, "files": files, "artifact_kind": "modal_volume_import",
                   "training": record}
        s3.objects[("models", f"trained/{MANIFEST}")] = json.dumps(trained).encode()
        uris = {"original": "s3://models/original", "fine-tuned": "s3://models/trained"}
        models, prompts = pin_models(s3, uris, self.root / "cache")
        self.assertEqual(prompts, {"harmful one", "benign one", "benign two"})
        self.assertEqual(models["fine-tuned"]["training"]["kind"], "snapshot_legacy_training_pools")
        # A pool whose hash differs from the training record is refused.
        record["pools"]["harmless_train.json"]["sha256"] = "1" * 64
        s3.objects[("models", f"trained/{MANIFEST}")] = json.dumps(trained).encode()
        with self.assertRaisesRegex(ValueError, "harmless_train.json is missing or differs"):
            pin_models(s3, uris, self.root / "cache")


@unittest.skipUnless(importlib.util.find_spec("modal"), "Install the modal extra")
class ModalTrainTest(unittest.TestCase):
    def test_arguments_produce_the_run_names_train_v1_chooses(self):
        modal_train = load("modal_train_tests", REPO / "reproduce" / "modal_train.py")
        self.assertEqual(modal_train.v1_defaults(), v1_defaults())
        unset = dict.fromkeys(train_v1.SETTINGS)
        self.assertEqual(modal_train.training_arguments({**unset, "lam_max": 0.0, "seed": 2}, False),
                         ("v1-seed2-lambda0", ["--lam-max", "0", "--seed", "2"]))
        self.assertEqual(modal_train.training_arguments({**unset, "refuse_weight": 0.1}, True),
                         ("v1-beta0.1-dry-run", ["--refuse-weight", "0.1", "--dry-run"]))
        self.assertEqual(modal_train.training_arguments({**unset, "alpha": 1.0}, False), ("v1", []))


@unittest.skipUnless(ML_AVAILABLE, "Install the runtime and training extras")
class LegacyLossWeightTest(unittest.TestCase):
    def test_refuse_weight_scales_only_the_refusal_term(self):
        # Load legacy/v1 in a fresh interpreter: its `common` and `defense` packages would shadow ours.
        script = textwrap.dedent(f"""
            import sys, types
            sys.modules["modelscope"] = types.SimpleNamespace(snapshot_download=None)
            sys.path.insert(0, {str(LEGACY)!r})
            import torch
            from defense import train
            parts = {{"refuse": torch.tensor(2.0), "retain": torch.tensor(3.0), "obf": torch.tensor(5.0)}}
            train.refusal_loss = lambda logits, batch: parts["refuse"]
            train.retain_loss = lambda model, logits, batch: parts["retain"]
            train.mean_gap_loss = lambda h, b: parts["obf"]
            train.eoi_positions = lambda length, n: None
            train.gather_resid = lambda states, layers, positions: None
            model = lambda **kwargs: types.SimpleNamespace(logits=None, hidden_states=None)
            batch = {{"input_ids": None, "attention_mask": None, "prompt_len": None}}
            base = dict(n_eoi=5, layers=[0], warmup_steps=0, ramp_steps=1, lam_max=1.0, alpha=1.0)
            for beta in (None, 1.0, 0.0, 0.5):
                cfg = dict(base) if beta is None else dict(base, refuse_weight=beta)
                loss, logs = train.training_step(model, batch, batch, 10, cfg)
                print(beta, loss.item(), logs["L_refuse"])
        """)
        output = subprocess.run([sys.executable, "-c", script], check=True, capture_output=True, text=True,
                                cwd=REPO).stdout.split("\n")
        rows = [line.split() for line in output if line]
        # loss = beta * 2 + 1 * 3 + 1 * 5; the logged refusal loss stays unweighted.
        self.assertEqual([(beta, float(loss), float(refuse)) for beta, loss, refuse in rows],
                         [("None", 10.0, 2.0), ("1.0", 10.0, 2.0), ("0.0", 8.0, 2.0), ("0.5", 9.0, 2.0)])


if __name__ == "__main__":
    unittest.main()
