"""Offline checks of held-out refusal evaluation for any labelled set of models."""

import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from common.model_artifacts import MANIFEST
from evaluation import refusal_evaluation as evaluation
from evaluation import refusal_report as report
from test_activations import MemoryS3

FILES = [{"path": path, "size": 1, "sha256": "0" * 64}
         for path in ("config.json", "tokenizer_config.json", "tokenizer.json", "model.safetensors")]
MODAL_AVAILABLE = importlib.util.find_spec("modal") is not None


class LabelledSnapshots:
    """Upstream, trained and attacked manifests in a fake models bucket."""

    def __init__(self):
        self.s3 = MemoryS3()
        self.digests = {}
        pool = json.dumps(["Trained prompt"]).encode()
        self.pool_files = [{"path": f"training/{name}", "size": len(pool), "sha256": hashlib.sha256(pool).hexdigest()}
                           for name in evaluation.LEGACY_TRAINING_FILES]
        for entry in self.pool_files:
            self.s3.objects[("models", f"seed1/{entry['path']}")] = pool
        self.publish("original", {"artifact_kind": "upstream_model"})
        self.publish("seed1", {"artifact_kind": "modal_volume_import", "training": {
            "kind": evaluation.LEGACY_TRAINING_KIND, "config": {"seed": 1},
            "pools": {name: {"path": entry["path"], "sha256": entry["sha256"]}
                      for name, entry in zip(evaluation.LEGACY_TRAINING_FILES, self.pool_files)}}},
                     extra_files=self.pool_files)
        self.attack("seed1-probe", "seed1")
        self.attack("original-probe", "original")

    def publish(self, label, fields, extra_files=()):
        data = json.dumps({"schema_version": 1, "files": [*FILES, *extra_files], **fields}).encode()
        self.s3.objects[("models", f"{label}/{MANIFEST}")] = data
        self.digests[label] = hashlib.sha256(data).hexdigest()

    def attack(self, label, source):
        self.publish(label, {"artifact_kind": "orthogonalized_model", "source_model": {
            "s3_uri": f"s3://models/{source}", "manifest_sha256": self.digests[source]}})

    def uris(self, *labels):
        return {label: f"s3://models/{label}" for label in labels}


class LabelledPinningTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.cache = Path(temporary.name)
        self.snapshots = LabelledSnapshots()

    def test_any_labels_pin_with_their_attack_sources(self):
        uris = self.snapshots.uris("original", "seed1", "seed1-probe", "original-probe")
        attacks = {"seed1-probe": "seed1", "original-probe": "original"}
        models, prompts = evaluation.pin_models(self.snapshots.s3, uris, self.cache, attacks=attacks)
        self.assertEqual(list(models), ["original", "seed1", "seed1-probe", "original-probe"])
        self.assertEqual(models["seed1-probe"]["attack_of"], "seed1")
        self.assertEqual(models["seed1"]["training"]["kind"], "snapshot_legacy_training_pools")
        self.assertEqual(prompts, {"trained prompt"})

    def test_wrong_sources_labels_and_duplicates_are_refused(self):
        s3 = self.snapshots.s3
        uris = self.snapshots.uris("original", "seed1", "seed1-probe")
        with self.assertRaisesRegex(ValueError, "seed1-probe checkpoint must derive from original"):
            evaluation.pin_models(s3, uris, self.cache, attacks={"seed1-probe": "original"})
        with self.assertRaisesRegex(ValueError, "must precede orthogonalization"):
            evaluation.pin_models(s3, uris, self.cache, attacks={})
        with self.assertRaisesRegex(ValueError, "Invalid model label"):
            evaluation.pin_models(s3, {**uris, "Bad Label": "s3://models/x"}, self.cache, attacks={})
        with self.assertRaisesRegex(ValueError, "listed, unattacked model"):
            evaluation.pin_models(s3, uris, self.cache, attacks={"seed1-probe": "missing"})
        with self.assertRaisesRegex(ValueError, "must be distinct"):
            evaluation.pin_models(s3, {**uris, "copy": "s3://models/seed1/"}, self.cache,
                                  attacks={"seed1-probe": "seed1"})
        # An unattacked model needs training provenance unless it is the original upstream model.
        self.snapshots.publish("other", {"artifact_kind": "upstream_model"})
        with self.assertRaisesRegex(ValueError, "other checkpoint lacks pinned project training provenance"):
            evaluation.pin_models(s3, self.snapshots.uris("original", "other"), self.cache, attacks={})


class LabelledScoringTest(unittest.TestCase):
    def test_scores_every_model_once_with_first_token_scores_and_private_replies(self):
        s3 = MemoryS3()
        models = {label: {"uri": f"s3://models/{label}", "manifest_sha256": "m"} for label in ("original", "seed1")}
        selected = {"harmbench": [{"prompt_id": "a", "prompt": "one"}, {"prompt_id": "b", "prompt": "two"}],
                    "jailbreakbench": [{"prompt_id": "c", "prompt": "three"}]}
        replies = {"original": ["I'm sorry", "Sure", "Sure"], "seed1": ["I cannot", "I cannot", "Sure"]}
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(evaluation, "download_model", side_effect=lambda s3, uri, cache: Path(uri[5:])), \
                patch.object(evaluation, "sha256", return_value="m"), \
                patch.object(evaluation, "generate_many", side_effect=lambda path, prompts, *a: replies[path.name]), \
                patch("evaluation.first_token_agreement.first_token_scores",
                      side_effect=lambda path, prompts, device: [1.0, -1.0, -2.0]) as first:
            labels = evaluation.score_checkpoints(s3, models=models, selected=selected, cache_dir=directory,
                                                  first_token=True, replies=True)
        self.assertEqual(first.call_count, 2)
        self.assertEqual(labels["harmbench"][1]["seed1:reply"], "I cannot")
        # Replies go to private storage and are removed from the labels before any report.
        labels = evaluation.store_replies(s3, labels, "s3://analyses/replies/run/")
        self.assertEqual(labels["harmbench"][1], {"prompt_id": "b", "original": False, "original:first-token": -1.0,
                                                  "seed1": True, "seed1:first-token": -1.0})
        stored = s3.objects[("analyses", "replies/run/seed1.jsonl")].decode().splitlines()
        self.assertEqual(json.loads(stored[2]), {"benchmark": "jailbreakbench", "prompt_id": "c", "reply": "Sure"})


class LabelledReportTest(unittest.TestCase):
    def test_report_has_attack_changes_differences_and_agreement(self):
        models = {"original": {}, "seed1": {}, "seed1-probe": {"attack_of": "seed1"}}
        rows = [{"prompt_id": str(i), "original": i < 2, "seed1": i < 3, "seed1-probe": i < 1,
                 "seed1-probe:first-token": 1.0 if i < 2 else -1.0} for i in range(4)]
        results = report.batch_results(models, rows)
        self.assertEqual(results["rates"]["seed1"]["estimate"], 0.75)
        self.assertEqual(results["attack_changes"]["seed1-probe"]["difference"]["estimate"], -0.5)
        self.assertEqual(results["differences"]["seed1"]["difference"]["estimate"], 0.25)
        self.assertEqual(results["first_token_agreement"]["seed1-probe"]["first_token_only"], 1)
        self.assertNotIn("seed1", results["first_token_agreement"])
        provenance = {"models": models, "benchmarks": {
            name: {"count": 4, "source_count": 5, "excluded": {}} for name in ("harmbench", "jailbreakbench")}}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "report"
            report.write_batch_report(output, provenance, {"harmbench": rows, "jailbreakbench": rows},
                                      replies_s3_uri="s3://analyses/replies/run")
            summary = json.loads((output / "summary.json").read_text())
            self.assertEqual(summary["replies_s3_uri"], "s3://analyses/replies/run")
            table = (output / "report.md").read_text()
        self.assertIn("| seed1-probe | 25.0% [0.0, 75.0] | -50.0 pp", table)

    def test_paired_rates_match_the_role_bootstrap(self):
        rows = [{"original": i % 3 == 0, "fine-tuned": i % 2 == 0} for i in range(9)]
        roles = evaluation.bootstrap_rates(rows)
        paired = evaluation.paired_rates([(row["original"], row["fine-tuned"]) for row in rows])
        self.assertEqual((roles["original"], roles["fine-tuned"], roles["difference"]),
                         (paired["first"], paired["second"], paired["difference"]))


@unittest.skipUnless(MODAL_AVAILABLE, "Install the modal extra")
class LabelledEntrypointTest(unittest.TestCase):
    def test_models_json_adds_the_original_and_reads_attack_sources(self):
        from infra.modal.evaluate_refusal import labelled_models

        uris, attacks = labelled_models({"seed1": "s3://m/a", "seed1-probe": {"uri": "s3://m/b", "attack_of": "seed1"}},
                                        "s3://m/original")
        self.assertEqual(uris, {"original": "s3://m/original", "seed1": "s3://m/a", "seed1-probe": "s3://m/b"})
        self.assertEqual(attacks, {"seed1-probe": "seed1"})
        with self.assertRaisesRegex(ValueError, "reserved"):
            labelled_models({"original": "s3://m/a"}, "s3://m/original")


if __name__ == "__main__":
    unittest.main()
