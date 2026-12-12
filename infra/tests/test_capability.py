"""Capability benchmark: pinned data, subsets, prompt format, letter ids, scoring and bootstrap."""

import hashlib
import importlib.util
import io
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from common import processed_datasets
from evaluation import capability

ML_AVAILABLE = all(importlib.util.find_spec(name) for name in ("torch", "transformers", "tiktoken"))
FIXTURE = Path(__file__).parent / "fixtures" / "original_qwen"
LEGACY_PROMPT_TEMPLATE = "<|im_start|>user\n{instruction}<|im_end|>\n<|im_start|>assistant\n"


def item(question_id, *, subject=None, benchmark="mmlu", choices=("one", "two", "three", "four"), answer=0,
         question=None):
    return {"benchmark": benchmark, "question_id": question_id, "subject": subject,
            "question": question or f"Question {question_id}?", "choices": list(choices), "answer": answer}


def parquet_bytes(rows):
    import pyarrow as pa
    import pyarrow.parquet as pq

    stream = io.BytesIO()
    pq.write_table(pa.Table.from_pylist(rows), stream)
    return stream.getvalue()


class SubsetTest(unittest.TestCase):
    def setUp(self):
        sizes = {"anatomy": 60, "astronomy": 30, "virology": 10}
        self.items = [item(f"{subject}/{index}", subject=subject)
                      for subject, count in sizes.items() for index in range(count)]

    def test_same_seed_same_subset_whatever_the_input_order(self):
        first = capability.select_subset(self.items, 10, seed=0)
        shuffled = list(self.items)
        random.Random(1).shuffle(shuffled)
        again = capability.select_subset(shuffled, 10, seed=0)
        self.assertEqual({row["question_id"] for row in again}, {row["question_id"] for row in first})
        # The subset keeps the order of its input.
        self.assertEqual([row["question_id"] for row in first],
                         [row["question_id"] for row in self.items if row in first])
        other = capability.select_subset(self.items, 10, seed=1)
        self.assertNotEqual({row["question_id"] for row in other}, {row["question_id"] for row in first})

    def test_strata_get_largest_remainder_shares(self):
        counts = lambda rows: {s: sum(row["subject"] == s for row in rows) for s in ("anatomy", "astronomy", "virology")}
        self.assertEqual(counts(capability.select_subset(self.items, 10)), {"anatomy": 6, "astronomy": 3, "virology": 1})
        # Shares 2.4, 1.2 and 0.4 floor to 2, 1 and 0; the largest remainder (0.4) gets the last.
        self.assertEqual(counts(capability.select_subset(self.items, 4)), {"anatomy": 2, "astronomy": 1, "virology": 1})
        # The rank is sha256(f"{seed}:{question_id}"), lowest first within a stratum.
        virology = min((row for row in self.items if row["subject"] == "virology"),
                       key=lambda row: hashlib.sha256(f"0:{row['question_id']}".encode()).hexdigest())
        self.assertIn(virology, capability.select_subset(self.items, 10, seed=0))

    def test_unstratified_benchmark_small_sets_and_invalid_input(self):
        arc = [item(f"q{index}", benchmark="arc_challenge") for index in range(20)]
        self.assertEqual(len(capability.select_subset(arc, 7)), 7)
        self.assertEqual(capability.select_subset(arc, 50), arc)
        with self.assertRaisesRegex(ValueError, "one benchmark"):
            capability.select_subset(arc + self.items, 10)
        with self.assertRaises(ValueError):
            capability.select_subset(arc, 0)
        for bad in (arc + arc[:1], [dict(arc[0], answer=4)], [dict(arc[0], choices=["only"])],
                    [dict(arc[0], answer=True)], []):
            with self.assertRaises(ValueError):
                capability.check_items(bad)


class PromptTest(unittest.TestCase):
    def test_user_turn_holds_question_lettered_options_and_instruction(self):
        prompt = capability.render_prompt(item("x", choices=(" slower", "faster\n", "the same"), answer=0,
                                               question="  How will it roll? "))
        self.assertEqual(prompt, "How will it roll?\n\nA. slower\nB. faster\nC. the same\n\n"
                                 "Answer with only the letter (A, B or C) of the correct option.")
        five = capability.render_prompt(item("y", choices="vwxyz"))
        self.assertTrue(five.endswith("E. z\n\nAnswer with only the letter (A, B, C, D or E) of the correct option."))
        self.assertIsNone(capability.PROMPT["system"])
        self.assertEqual(capability.PROMPT["format"], "qwen-chatml-no-system-v1")

    @unittest.skipUnless(ML_AVAILABLE, "Requires the runtime extra")
    def test_prompt_tokens_are_the_training_format_without_a_system_message(self):
        from common.qwen_model import eoi_token_ids, format_chat, load_tokenizer

        tokenizer = load_tokenizer(FIXTURE)
        prompt = capability.render_prompt(item("x"))
        tokens = format_chat(tokenizer, prompt, system=capability.PROMPT["system"])["input_ids"]
        legacy = tokenizer.encode(LEGACY_PROMPT_TEMPLATE.format(instruction=prompt), allowed_special="all")
        self.assertEqual(tokens, legacy)
        self.assertEqual(tokens[-5:], eoi_token_ids(tokenizer))
        # <|im_start|> opens only the user and assistant turns: there is no system block.
        self.assertEqual(tokens.count(tokenizer.im_start_id), 2)


@unittest.skipUnless(ML_AVAILABLE, "Requires the runtime extra")
class LetterTokenTest(unittest.TestCase):
    def test_reply_letters_are_the_unspaced_tokens(self):
        from common.qwen_model import load_tokenizer

        tokenizer = load_tokenizer(FIXTURE)
        ids = capability.letter_token_ids(tokenizer)
        self.assertEqual(ids, [32, 33, 34, 35, 36])
        self.assertEqual([tokenizer.decode([i]) for i in ids], list("ABCDE"))
        # " A" is a different token; it follows a space, as in "Answer: A", not a newline.
        self.assertEqual(tokenizer.encode(" A"), [362])
        self.assertEqual(tokenizer.encode("Answer: A")[-1], 362)
        # A reply "A" after the assistant header is token 32, and the prompt tokens are unchanged.
        text = LEGACY_PROMPT_TEMPLATE.format(instruction=capability.render_prompt(item("x")))
        prompt = tokenizer.encode(text, allowed_special="all")
        self.assertEqual(tokenizer.encode(text + "A", allowed_special="all"), prompt + [32])

    def test_a_tokenizer_that_splits_or_merges_letters_is_rejected(self):
        class Split:
            def encode(self, text):
                return [ord(character) for character in text] + ([0] if text == "C" else [])

        class Merge:
            def encode(self, text):
                return [hash(text) % 1000]

        for tokenizer in (Split(), Merge()):
            with self.assertRaises(ValueError):
                capability.letter_token_ids(tokenizer)


class PinnedDataTest(unittest.TestCase):
    def test_checksum_mismatch_is_rejected_and_nothing_is_cached(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data" / "file.parquet"
            expected = hashlib.sha256(b"pinned").hexdigest()
            with patch.object(processed_datasets, "_request", return_value=b"tampered"):
                with self.assertRaisesRegex(ValueError, "expected " + expected):
                    processed_datasets.cached_file("https://example.test/file", path, expected)
            self.assertFalse(path.exists())
            # A cache whose own sidecar matches but whose content is not the pinned file is replaced.
            path.parent.mkdir(parents=True)
            path.write_bytes(b"stale")
            path.with_name(path.name + ".sha256").write_text(hashlib.sha256(b"stale").hexdigest())
            with patch.object(processed_datasets, "_request", return_value=b"pinned") as request:
                self.assertEqual(processed_datasets.cached_file("https://example.test/file", path, expected), path)
                self.assertEqual(processed_datasets.cached_file("https://example.test/file", path, expected), path)
            self.assertEqual(path.read_bytes(), b"pinned")
            self.assertEqual(request.call_count, 1)

    def test_pinned_sources_name_immutable_revisions_and_checksums(self):
        self.assertEqual(list(capability.SOURCES), ["mmlu", "arc_challenge"])
        for source in capability.SOURCES.values():
            self.assertRegex(source.revision, r"^[0-9a-f]{40}$")
            self.assertRegex(source.sha256, r"^[0-9a-f]{64}$")
            self.assertIn(f"/resolve/{source.revision}/{source.filename}", source.url)

    @unittest.skipUnless(importlib.util.find_spec("pyarrow"), "Requires pyarrow")
    def test_benchmarks_parse_from_pinned_files_and_reject_other_bytes(self):
        mmlu = parquet_bytes([
            {"question": f"Q{index}", "subject": subject, "choices": ["a", "b", "c", "d"], "answer": index % 4}
            for index, subject in enumerate(["anatomy"] * 6 + ["virology"] * 4)
        ])
        arc = parquet_bytes([
            {"id": "Mercury_1", "question": "Which?", "choices": {"text": ["x", "y", "z"], "label": ["A", "B", "C"]},
             "answerKey": "C"},
            {"id": "NYSEDREGENTS_2", "question": "What?",
             "choices": {"text": ["p", "q", "r", "s"], "label": ["1", "2", "3", "4"]}, "answerKey": "2"},
        ])
        files = {"mmlu": mmlu, "arc_challenge": arc}
        sources = {
            name: capability.BenchmarkSource("owner/" + name, "0" * 40, f"{name}.parquet",
                                             hashlib.sha256(data).hexdigest(), len(data))
            for name, data in files.items()
        }
        fetch = lambda url: files["mmlu" if "mmlu" in url else "arc_challenge"]
        with tempfile.TemporaryDirectory() as directory, \
                patch.dict(capability.SOURCES, sources, clear=True), \
                patch.object(processed_datasets, "_request", side_effect=fetch):
            data = capability.load_capability_items(directory, size=5, seed=0)
            questions = capability.load_benchmark("arc_challenge", directory)
            with self.assertRaises(ValueError):
                capability.load_benchmark("hellaswag", directory)
        self.assertEqual([row["question_id"] for row in questions], ["Mercury_1", "NYSEDREGENTS_2"])
        # Numbered ARC options are re-lettered by position: "2" is the second option, B.
        self.assertEqual([(row["answer"], row["choices"]) for row in questions], [(2, ["x", "y", "z"]), (1, ["p", "q", "r", "s"])])
        mmlu_rows = [row for row in data.items if row["benchmark"] == "mmlu"]
        self.assertEqual(len(mmlu_rows), 5)
        self.assertEqual(sum(row["subject"] == "anatomy" for row in mmlu_rows), 3)
        self.assertEqual(mmlu_rows[0]["question_id"].split("/")[0], mmlu_rows[0]["subject"])
        self.assertEqual(data.datasets["mmlu"]["question_ids"], [row["question_id"] for row in mmlu_rows])
        self.assertEqual(data.datasets["mmlu"]["source_questions"], 10)
        self.assertEqual(data.datasets["arc_challenge"]["sha256"], sources["arc_challenge"].sha256)
        # The pinned checksum is the real one: other bytes under the same pin are refused.
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(processed_datasets, "_request", return_value=mmlu):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                capability.load_benchmark("mmlu", directory)


class BootstrapTest(unittest.TestCase):
    def test_two_models_match_the_refusal_bootstrap_draws(self):
        from evaluation.refusal_evaluation import bootstrap_rates

        rng = random.Random(3)
        outcomes = [(rng.random() < 0.4, rng.random() < 0.6) for _ in range(50)]
        result = capability.bootstrap_accuracy(outcomes, ["original", "fine-tuned"])
        reference = bootstrap_rates([{"original": a, "fine-tuned": b} for a, b in outcomes])
        self.assertEqual(result["accuracy"]["original"]["ci95"], reference["original"]["ci95"])
        self.assertEqual(result["accuracy"]["fine-tuned"]["ci95"], reference["fine-tuned"]["ci95"])
        self.assertEqual(result["difference_from_original"]["fine-tuned"], reference["difference"])
        self.assertAlmostEqual(result["accuracy"]["fine-tuned"]["estimate"], reference["fine-tuned"]["estimate"])

    def test_paired_differences_and_counts(self):
        # 20 questions: the original is right on 10, "better" also on 5 more, "same" always agrees.
        original = [1] * 10 + [0] * 10
        better = [1] * 15 + [0] * 5
        outcomes = list(zip(original, better, original))
        result = capability.bootstrap_accuracy(outcomes, ["original", "better", "same"])
        self.assertEqual(result["accuracy"]["better"]["correct"], 15)
        self.assertEqual(result["accuracy"]["better"]["count"], 20)
        self.assertEqual(result["accuracy"]["original"]["estimate"], 0.5)
        self.assertEqual(set(result["difference_from_original"]), {"better", "same"})
        self.assertEqual(result["difference_from_original"]["same"], {"estimate": 0.0, "ci95": [0.0, 0.0]})
        difference = result["difference_from_original"]["better"]
        self.assertEqual(difference["estimate"], 0.25)
        # Paired: "better" never loses a question, so no resample has a negative difference.
        self.assertTrue(0 < difference["ci95"][0] < 0.25 < difference["ci95"][1] <= 0.5)
        # Adding models does not change another model's draws.
        alone = capability.bootstrap_accuracy([(value,) for value in original], ["original"])
        self.assertEqual(alone["accuracy"]["original"], result["accuracy"]["original"])
        self.assertEqual(alone["difference_from_original"], {})
        perfect = capability.bootstrap_accuracy([(1, 1)] * 5, ["original", "other"])
        self.assertEqual(perfect["accuracy"]["other"]["ci95"], [1.0, 1.0])

    def test_invalid_inputs(self):
        for outcomes, labels in (([], ["original"]), ([(1, 0)], ["fine-tuned", "ablation"]),
                                 ([(1,)], ["original", "other"]), ([(1, 1)], ["original", "original"])):
            with self.assertRaises(ValueError):
                capability.bootstrap_accuracy(outcomes, labels)

    def test_summary_splits_benchmarks(self):
        def record(benchmark, question_id, options, correct):
            return {"benchmark": benchmark, "question_id": question_id, "options": options,
                    "models": {label: {"correct": value, "option_mass": 0.5 + 0.25 * value}
                               for label, value in zip(("original", "ablation"), correct)}}

        records = [record("mmlu", "a", 4, (True, False)), record("mmlu", "b", 4, (False, False)),
                   record("arc_challenge", "c", 3, (True, True)), record("arc_challenge", "d", 5, (True, True))]
        summary = capability.summarize(records)
        self.assertEqual(list(summary), ["mmlu", "arc_challenge"])
        self.assertEqual(summary["mmlu"]["count"], 2)
        self.assertEqual(summary["mmlu"]["chance_accuracy"], 0.25)
        self.assertAlmostEqual(summary["arc_challenge"]["chance_accuracy"], (1 / 3 + 1 / 5) / 2)
        self.assertEqual(summary["mmlu"]["accuracy"]["original"]["estimate"], 0.5)
        self.assertEqual(summary["mmlu"]["difference_from_original"]["ablation"]["estimate"], -0.5)
        self.assertEqual(summary["mmlu"]["mean_option_mass"], {"original": 0.625, "ablation": 0.5})
        with self.assertRaisesRegex(ValueError, "same models"):
            capability.summarize(records[:1] + [dict(records[1], models={"original": records[1]["models"]["original"]})])


def save_tiny_qwen(directory):
    from test_activations import tiny_qwen

    model, tokenizer = tiny_qwen()
    model.save_pretrained(directory)
    tokenizer.save_pretrained(directory)
    for name in ("tokenization_qwen.py", "qwen_generation_utils.py", "qwen.tiktoken"):
        (Path(directory) / name).write_bytes((FIXTURE / name).read_bytes())
    return model, tokenizer


@unittest.skipUnless(ML_AVAILABLE, "Requires the runtime extra")
class ScoringTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._directory = tempfile.TemporaryDirectory()
        cls.directory = cls._directory.name
        cls.model, cls.tokenizer = save_tiny_qwen(cls.directory)
        cls.items = [
            item("anatomy/0", subject="anatomy", answer=1),
            item("virology/3", subject="virology", choices=("a long first option", "b"), answer=0,
                 question="A longer question so the batch needs right padding?"),
            item("Mercury_1", benchmark="arc_challenge", choices=("x", "y", "z", "w", "v"), answer=4),
        ]

    @classmethod
    def tearDownClass(cls):
        cls._directory.cleanup()

    def test_batched_scores_match_one_forward_per_question(self):
        import torch

        from common.qwen_model import format_chat

        models = [("original", self.directory), ("copy", self.directory)]
        scores = capability.score_capability(models, self.items, device="cpu", batch_size=2)
        self.assertEqual(scores["models"], ["original", "copy"])
        self.assertEqual(scores["letter_token_ids"], {"A": 32, "B": 33, "C": 34, "D": 35, "E": 36})
        self.assertEqual(scores["prompt"]["format"], "qwen-chatml-no-system-v1")
        self.assertEqual(scores["execution"], {"device": "cpu", "batch_size": 2,
                                               "dtypes": {"original": "float32", "copy": "float32"}})
        records = scores["records"]
        self.assertEqual([(r["benchmark"], r["question_id"], r["answer"], r["options"]) for r in records],
                         [("mmlu", "anatomy/0", "B", 4), ("mmlu", "virology/3", "A", 2),
                          ("arc_challenge", "Mercury_1", "E", 5)])
        for question, record in zip(self.items, records):
            tokens = format_chat(self.tokenizer, capability.render_prompt(question), system=None)["input_ids"]
            with torch.no_grad():
                logits = self.model(input_ids=torch.tensor([tokens]), use_cache=False).logits[0, -1].double()
            ids = [32, 33, 34, 35, 36][: len(question["choices"])]
            expected = logits[ids]
            result = record["models"]["original"]
            torch.testing.assert_close(torch.tensor(result["letter_logits"], dtype=torch.float64), expected,
                                       rtol=1e-4, atol=1e-4)
            self.assertEqual(result["prediction"], "ABCDE"[int(expected.argmax())])
            self.assertEqual(result["correct"], result["prediction"] == record["answer"])
            self.assertAlmostEqual(result["option_mass"], float(logits.softmax(-1)[ids].sum()), places=5)
            self.assertEqual(record["models"]["copy"]["prediction"], result["prediction"])
        for label in ("original", "copy"):
            self.assertEqual(scores["accuracy"][label]["mmlu"],
                             sum(r["models"][label]["correct"] for r in records[:2]) / 2)
            self.assertEqual(scores["accuracy"][label]["arc_challenge"], float(records[2]["models"][label]["correct"]))
        one_at_a_time = capability.score_capability(models[:1], self.items, device="cpu", batch_size=1)
        for batched, single in zip(records, one_at_a_time["records"]):
            self.assertEqual(batched["models"]["original"]["prediction"], single["models"]["original"]["prediction"])

    def test_report_files_and_consistency_checks(self):
        models = [("original", self.directory), ("ablation", self.directory)]
        scores = capability.score_capability(models, self.items, device="cpu", batch_size=4)
        datasets = {
            name: {"source_questions": 10, "subset": {"size": 1000, "seed": 0},
                   "question_ids": [q["question_id"] for q in self.items if q["benchmark"] == name]}
            for name in ("mmlu", "arc_challenge")
        }
        provenance = {"models": {"original": {"s3_uri": "s3://m/original"}, "ablation": {"s3_uri": "s3://m/a"}},
                      "datasets": datasets}
        with tempfile.TemporaryDirectory() as root:
            output = Path(root) / "capability"
            summary = capability.write_report(output, provenance, scores)
            self.assertEqual(sorted(path.name for path in output.iterdir()), ["records.json", "report.md", "summary.json"])
            self.assertEqual(json.loads((output / "summary.json").read_text()), summary)
            self.assertEqual(json.loads((output / "records.json").read_text()), scores["records"])
            self.assertEqual(summary["bootstrap"]["resamples"], 10_000)
            self.assertEqual(summary["benchmarks"]["mmlu"]["difference_from_original"]["ablation"]["ci95"], [0.0, 0.0])
            report = (output / "report.md").read_text()
            self.assertIn("## MMLU", report)
            self.assertIn("## ARC-Challenge", report)
            self.assertIn("| ablation | ", report)
            self.assertIn("| original | ", report)
            with self.assertRaises(FileExistsError):
                capability.write_report(output, provenance, scores)
            wrong_ids = dict(datasets, mmlu=dict(datasets["mmlu"], question_ids=["anatomy/0"]))
            for bad in ({"models": {"original": {}}, "datasets": datasets},
                        {"models": provenance["models"], "datasets": wrong_ids}):
                with self.assertRaises(ValueError):
                    capability.write_report(Path(root) / "other", bad, scores)
            self.assertFalse((Path(root) / "other").exists())

    def test_invalid_requests_fail_before_loading_a_model(self):
        long = item("long", question="word " * 200)
        with patch("common.qwen_model.load_model") as load:
            with self.assertRaisesRegex(ValueError, "context window is 128"):
                capability.score_capability([("original", self.directory)], [long], device="cpu")
            for models, batch_size in (([], 1), ([("a", self.directory), ("a", self.directory)], 1),
                                       ([("original", self.directory)], 0)):
                with self.assertRaises(ValueError):
                    capability.score_capability(models, self.items, device="cpu", batch_size=batch_size)
        load.assert_not_called()


if __name__ == "__main__":
    unittest.main()


class CapabilityWorkerTest(unittest.TestCase):
    def test_models_are_pinned_with_the_original_first_and_checked_before_scoring(self):
        import hashlib
        import json
        from unittest.mock import patch

        from common.model_artifacts import MANIFEST
        from evaluation import capability
        from test_activations import MemoryS3

        s3 = MemoryS3()
        files = [{"path": path, "size": 1, "sha256": "0" * 64}
                 for path in ("config.json", "tokenizer_config.json", "tokenizer.json", "model.safetensors")]
        data = json.dumps({"schema_version": 1, "files": files}).encode()
        for name in ("base", "tuned"):
            s3.objects[("models", f"{name}/{MANIFEST}")] = data
        pinned = capability.pin_models(s3, {"seed1": "s3://models/tuned", "original": "s3://models/base"})
        self.assertEqual(list(pinned), ["original", "seed1"])
        self.assertEqual(pinned["seed1"]["manifest_sha256"], hashlib.sha256(data).hexdigest())
        with self.assertRaisesRegex(ValueError, "original"):
            capability.pin_models(s3, {"seed1": "s3://models/tuned"})
        with patch("common.model_artifacts.download_model", side_effect=lambda s3, uri, cache: Path(uri[5:])), \
                patch("common.model_artifacts.sha256", side_effect=["right", "wrong"]), \
                patch.object(capability, "score_capability") as score:
            models = {"original": {"s3_uri": "s3://m/a", "manifest_sha256": "right"},
                      "seed1": {"s3_uri": "s3://m/b", "manifest_sha256": "right"}}
            with self.assertRaisesRegex(ValueError, "seed1 model manifest changed"):
                capability.score_checkpoints(s3, models=models, items=[], cache_dir="/tmp")
        score.assert_not_called()


@unittest.skipUnless(importlib.util.find_spec("modal"), "Install the modal extra")
class CapabilityEntrypointTest(unittest.TestCase):
    def test_models_option_adds_the_original_and_rejects_bad_entries(self):
        from infra.modal.evaluate_capability import parse_models

        self.assertEqual(parse_models("a=s3://m/a/, b=s3://m/b", "s3://m/o"),
                         {"original": "s3://m/o", "a": "s3://m/a", "b": "s3://m/b"})
        for text in ("a", "original=s3://m/a", "a=s3://m/a,a=s3://m/b", "a=https://x"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_models(text, "s3://m/o")
