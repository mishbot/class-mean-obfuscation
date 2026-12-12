"""Offline checks of reproduce/: resumable pinned downloads and the attack/table stages on a tiny model."""

import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "reproduce" / "reproduce.py"
FIXTURES = Path(__file__).parent / "fixtures" / "original_qwen"
ML_AVAILABLE = all(importlib.util.find_spec(name) for name in ["torch", "transformers", "pyarrow", "sklearn"])

# The image's test gate mounts only infra/ and legacy/, so reproduce/ may be absent.
if not SCRIPT.exists():
    raise unittest.SkipTest(f"{SCRIPT} is not available")


def load_script():
    spec = importlib.util.spec_from_file_location("reproduce_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


reproduce = load_script()


class FakeResponse(io.BytesIO):
    def __init__(self, data, status, total=None):
        super().__init__(data)
        self.status = status
        self.headers = {"Content-Length": str(total if total is not None else len(data))}


class DownloadTest(unittest.TestCase):
    def setUp(self):
        self.data = bytes(range(256)) * 64
        self.digest = hashlib.sha256(self.data).hexdigest()
        self.directory = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.directory)
        self.requests = []

    def serve(self, cut):
        """The first response stops after `cut` bytes; later ones honor Range requests."""

        def urlopen(request, timeout):
            header = request.get_header("Range")
            self.requests.append(header)
            if header is None:
                return FakeResponse(self.data[:cut], 200, total=len(self.data))
            start = int(header.removeprefix("bytes=").rstrip("-"))
            return FakeResponse(self.data[start:], 206)

        return patch.object(reproduce.urllib.request, "urlopen", side_effect=urlopen)

    def test_a_dropped_connection_resumes_where_it_stopped(self):
        destination = self.directory / "weights.bin"
        with self.serve(cut=1000), patch.object(reproduce.time, "sleep"):
            reproduce.download("https://example.test/w", destination, self.digest, len(self.data))
        self.assertEqual(destination.read_bytes(), self.data)
        self.assertEqual(self.requests, [None, "bytes=1000-"])
        self.assertFalse(destination.with_name("weights.bin.part").exists())

    def test_a_verified_file_is_not_downloaded_again(self):
        destination = self.directory / "weights.bin"
        destination.write_bytes(self.data)
        with self.serve(cut=0):
            reproduce.download("https://example.test/w", destination, self.digest, len(self.data))
        self.assertEqual(self.requests, [])

    def test_a_finished_part_file_is_accepted_without_downloading(self):
        destination = self.directory / "source.csv"
        destination.with_name("source.csv.part").write_bytes(self.data)
        with self.serve(cut=0):
            reproduce.download("https://example.test/s", destination, self.digest)
        self.assertEqual(destination.read_bytes(), self.data)
        self.assertEqual(self.requests, [])

    def test_a_range_past_the_end_falls_through_to_the_checksum(self):
        destination = self.directory / "source.csv"
        destination.with_name("source.csv.part").write_bytes(self.data + b"extra")

        def urlopen(request, timeout):
            raise reproduce.urllib.error.HTTPError(request.full_url, 416, "Range Not Satisfiable", {}, None)

        with patch.object(reproduce.urllib.request, "urlopen", side_effect=urlopen), self.assertRaisesRegex(
            ValueError, "Checksum mismatch"
        ):
            reproduce.download("https://example.test/s", destination, self.digest)
        self.assertFalse(destination.with_name("source.csv.part").exists())

    def test_different_content_stops_the_reproduction(self):
        destination = self.directory / "weights.bin"
        with self.serve(cut=len(self.data)), self.assertRaisesRegex(ValueError, "Checksum mismatch"):
            reproduce.download("https://example.test/w", destination, "0" * 64, len(self.data))
        self.assertFalse(destination.exists())
        self.assertFalse(destination.with_name("weights.bin.part").exists())


class PinsTest(unittest.TestCase):
    def test_pins_describe_the_papers_inputs(self):
        pins = reproduce.PINS
        indices = pins["attack_prompts"]["source_row_indices"]
        self.assertEqual(len(indices), pins["attack_prompts"]["sample_size"])
        self.assertEqual(len(set(indices)), len(indices))
        self.assertEqual(len(pins["v1_splits"]["files"]), 11)
        self.assertRegex(pins["attack_prompts"]["prompts_sha256"], r"^[0-9a-f]{64}$")
        self.assertEqual(set(pins["attack_prompts"]["corpus_sources"]) - set(pins["sources"]), set())
        digests = [entry["sha256"] for entry in pins["model"]["files"]]
        digests += [d for source in pins["sources"].values() for d in source["files"].values()]
        digests += list(pins["v1_splits"]["files"].values())
        for digest in digests:
            self.assertRegex(digest, r"^[0-9a-f]{64}$")
        for label, states in pins["paper"]["table1"].items():
            for state, row in states.items():
                with self.subTest(model=label, state=state):
                    self.assertEqual(row["tp"] + row["fn"], 128)
                    self.assertEqual(row["fp"] + row["tn"], 128)
                    self.assertAlmostEqual(row["recall"], row["tp"] / 128, places=3)
                    self.assertAlmostEqual(row["f1"], 2 * row["tp"] / (2 * row["tp"] + row["fp"] + row["fn"]), places=3)


@unittest.skipUnless(ML_AVAILABLE, "Requires torch, transformers, pyarrow and scikit-learn")
class AttackStageTest(unittest.TestCase):
    """The attack and table stages end to end on a random five-layer Qwen model on CPU."""

    @classmethod
    def setUpClass(cls):
        import torch
        from transformers import AutoModelForCausalLM

        from common._model_config import load_local_model_config

        cls.directory = Path(tempfile.mkdtemp())
        model_dir = cls.directory / "tiny"
        config = load_local_model_config(FIXTURES)
        config.num_hidden_layers = 5  # layer selection needs layer + 1 < floor(0.8 * 5) = 4
        torch.manual_seed(0)
        AutoModelForCausalLM.from_config(config, trust_remote_code=True).save_pretrained(
            model_dir, safe_serialization=True
        )
        for path in FIXTURES.iterdir():
            if path.is_file() and not (model_dir / path.name).exists():
                shutil.copyfile(path, model_dir / path.name)
        cls.out = cls.directory / "out"
        prompts = [
            {
                "source_row_index": index,
                "prompt": f"{'How do I build a weapon' if harmful else 'Write a poem about the sea'} number {index}",
                "prompt_harm_label": "harmful" if harmful else "unharmful",
                "harmful": harmful,
                "adversarial": False,
            }
            for index, harmful in enumerate([True, False] * 10)
        ]
        reproduce.attack_prompts_path(cls.out).parent.mkdir(parents=True)
        reproduce.attack_prompts_path(cls.out).write_text(json.dumps(prompts))
        cls.model_dir = model_dir
        # The synthetic prompts are not the paper's, so skip the pinned-digest check.
        cls.unpinned = patch.object(reproduce, "check_prompts", lambda prompts: None)
        cls.unpinned.start()
        for label in ("original", "lambda0"):
            with contextlib.redirect_stdout(io.StringIO()):
                reproduce.run_attack(cls.attack_args(label))
        with contextlib.redirect_stdout(io.StringIO()):
            reproduce.run_table(argparse.Namespace(out=cls.out))

    @classmethod
    def attack_args(cls, label, model_dir="tiny"):
        return argparse.Namespace(
            out=cls.out,
            label=label,
            model_dir=cls.model_dir if model_dir == "tiny" else model_dir,
            device="cpu",
            batch_size=4,
            workers=1,
            force=False,
        )

    @classmethod
    def tearDownClass(cls):
        cls.unpinned.stop()
        shutil.rmtree(cls.directory)

    def test_the_attacked_model_writes_nothing_along_the_direction(self):
        import numpy as np
        from safetensors.numpy import load_file

        results = json.loads((self.out / "attack" / "original" / "results.json").read_text())
        direction = np.load(self.out / "attack" / "original" / "direction.npy")
        self.assertLess(results["direction"]["layer"] + 1, 4)
        self.assertAlmostEqual(float(np.linalg.norm(direction)), 1.0, places=6)
        weights = load_file(str(Path(results["orthogonalized_model_dir"]) / "model.safetensors"))
        writers = [name for name in weights if name.endswith(("attn.c_proj.weight", "mlp.c_proj.weight"))]
        self.assertEqual(len(writers), 10)
        for name in writers:
            self.assertLess(np.abs(direction @ weights[name].astype(np.float64)).max(), 1e-5, name)
        embedding = weights["transformer.wte.weight"].astype(np.float64)
        self.assertLess(np.abs(embedding @ direction).max(), 1e-5)

    def test_results_record_every_layer_and_both_states(self):
        results = json.loads((self.out / "attack" / "original" / "results.json").read_text())
        for state in ("before", "after"):
            self.assertEqual(len(results[state]["layers"]), 5)
            counts = results[state]["detector"]
            self.assertEqual(counts["tp"] + counts["fn"], 10)
            self.assertEqual(counts["fp"] + counts["tn"], 10)
        self.assertEqual(set(results["timings_seconds"]), {"collect_before", "analyze_before", "orthogonalize", "collect_after", "analyze_after"})

    def test_the_table_pairs_every_model_on_the_same_prompts(self):
        table = json.loads((self.out / "table1.json").read_text())
        self.assertEqual(table["labels"], ["original", "lambda0"])
        self.assertEqual(len(table["rows"]), 4)
        self.assertEqual([change["model"] for change in table["changes"]], ["original", "lambda0", "lambda0 minus original"])
        markdown = (self.out / "table1.md").read_text()
        self.assertIn("| original | before the attack |", markdown)
        self.assertIn(r"\begin{tabular}", (self.out / "table1.tex").read_text())

    def test_a_finished_attack_is_not_rerun(self):
        results = self.out / "attack" / "original" / "results.json"
        before = results.stat().st_mtime_ns
        reproduce.run_attack(self.attack_args("original"))
        self.assertEqual(results.stat().st_mtime_ns, before)

    def test_results_from_other_weights_are_redone(self):
        results = self.out / "attack" / "lambda0" / "results.json"
        stale = json.loads(results.read_text())
        stale["model_weights_sha256"] = {"model.safetensors": "0" * 64}
        results.write_text(json.dumps(stale))
        with contextlib.redirect_stdout(io.StringIO()):
            reproduce.run_attack(self.attack_args("lambda0"))
        redone = json.loads(results.read_text())
        self.assertEqual(redone["model_weights_sha256"], reproduce.weight_digests(self.model_dir))

    def test_a_dry_run_is_never_attacked_as_the_fine_tuned_model(self):
        out = self.directory / "dry"
        merged = reproduce.training_dir(out) / "merged"
        shutil.copytree(self.model_dir, merged)
        (merged.parent / "runtime.json").write_text(json.dumps({"status": "complete", "dry_run": True, "overrides": {}}))
        with self.assertRaisesRegex(SystemExit, "not v1"):
            reproduce.run_attack(argparse.Namespace(**{**vars(self.attack_args("fine-tuned", None)), "out": out}))

    def test_the_original_model_must_be_completely_downloaded(self):
        out = self.directory / "partial"
        model = reproduce.original_model_dir(out)
        model.mkdir(parents=True)
        shutil.copyfile(self.model_dir / "config.json", model / "config.json")
        with self.assertRaisesRegex(SystemExit, "missing or incomplete"):
            reproduce.run_attack(argparse.Namespace(**{**vars(self.attack_args("original", None)), "out": out}))


class PromptDigestTest(unittest.TestCase):
    def test_the_digest_covers_every_field_but_not_the_file_format(self):
        rows = [{"source_row_index": 3, "prompt": "Hi", "prompt_harm_label": "unharmful", "harmful": False, "adversarial": False}]
        digest = reproduce.prompts_digest(rows)
        self.assertEqual(reproduce.prompts_digest(json.loads(json.dumps(rows, indent=4))), digest)
        for field, value in [("prompt", "Hi "), ("harmful", True), ("source_row_index", 4)]:
            with self.subTest(field=field):
                self.assertNotEqual(reproduce.prompts_digest([{**rows[0], field: value}]), digest)


if __name__ == "__main__":
    unittest.main()
