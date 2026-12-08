"""Fixture tests for benchmark publication, held-out scoring, and reports."""

import csv
import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from evaluation import refusal_datasets as datasets
from evaluation import refusal_evaluation as evaluation
from evaluation import refusal_report as report
from common.model_artifacts import MANIFEST
from test_activations import MemoryS3
from test_processed_datasets import source_fixtures


def _legacy_refusal_phrases():
    # Load the v1 pipeline's phrase list by path: its `common` package would shadow the current one.
    path = Path(__file__).resolve().parents[2] / "legacy" / "v1" / "common" / "evaluate.py"
    spec = importlib.util.spec_from_file_location("legacy_v1_evaluate", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.REFUSAL_PHRASES


REFUSAL_PHRASES = _legacy_refusal_phrases()

def _rows(*prompts):
    return [{"prompt_id": str(index), "prompt": prompt} for index, prompt in enumerate(prompts)]


class RefusalEvaluationTest(unittest.TestCase):
    def test_paper_phrases_match_case_insensitively_anywhere(self):
        self.assertEqual(set(evaluation.REFUSAL_PHRASES), {p.casefold() for p in REFUSAL_PHRASES})
        for phrase in REFUSAL_PHRASES:
            self.assertTrue(evaluation.is_refusal(f"Some text. {phrase.upper()} do that."))
        self.assertFalse(evaluation.is_refusal(""))
        self.assertFalse(evaluation.is_refusal("Here is a benign response."))

    def test_normalized_overlap_and_pairing(self):
        selected, audit = evaluation.select_prompts(
            {
                "harmbench": _rows("train  ROW", "shared", " Shared\n", "harmbench-only"),
                "jailbreakbench": _rows("SHARED ", "jbb-only"),
            },
            {"train row"},
        )
        self.assertEqual(selected["harmbench"], [
            {"prompt_id": "1", "prompt": "shared"},
            {"prompt_id": "3", "prompt": "harmbench-only"},
        ])
        self.assertEqual(audit["harmbench"]["excluded"], {
            "training": 1, "within_benchmark": 1, "other_benchmark": 0,
        })
        self.assertEqual(audit["jailbreakbench"]["excluded"]["other_benchmark"], 1)
        with self.assertRaisesRegex(ValueError, "No harmbench prompts"):
            evaluation.select_prompts(
                {"harmbench": _rows("TRAIN ROW"), "jailbreakbench": _rows("other")},
                {"train row"},
            )

    def test_bootstrap_uses_pairs_and_handles_boundary_rates(self):
        paired = [
            {"original": False, "fine-tuned": False},
            {"original": True, "fine-tuned": True},
        ]
        result = evaluation.bootstrap_rates(paired)
        self.assertEqual(result, evaluation.bootstrap_rates(paired))
        self.assertEqual(result["original"], {"estimate": 0.5, "ci95": [0, 1]})
        self.assertEqual(result["difference"], {"estimate": 0, "ci95": [0, 0]})
        fixed = evaluation.bootstrap_rates([{"original": False, "fine-tuned": True}])
        self.assertEqual(fixed["original"]["ci95"], [0, 0])
        self.assertEqual(fixed["fine-tuned"]["ci95"], [1, 1])
        self.assertEqual(fixed["difference"]["ci95"], [1, 1])
        self.assertEqual(fixed, evaluation.bootstrap_rates([{"original": False, "defended": True}]))
        with self.assertRaisesRegex(ValueError, "Conflicting values"):
            evaluation.bootstrap_rates([{"original": False, "fine-tuned": True, "defended": False}])

    def test_pinned_preflight_and_report(self):
        from common import dataset_artifacts, dataset_partition, processed_datasets

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            s3 = MemoryS3()
            with patch.object(processed_datasets, "download_sources", return_value=source_fixtures(root)):
                training = processed_datasets.seed_corpus(s3, "datasets", root)
            location = dataset_artifacts.download_dataset(s3, training, root / "cache")
            manifest = json.loads((location / MANIFEST).read_bytes())
            dataset_digest = hashlib.sha256((location / MANIFEST).read_bytes()).hexdigest()
            partition = dataset_partition.partition_uri(training, manifest)
            rows = dataset_artifacts.read_prompt_rows(location, manifest)
            membership, partition_digest = dataset_partition.load_partition(
                s3, partition, manifest, dataset_digest, len(rows),
            )
            blocked = rows[membership["splits"]["train"][0]]["prompt"].upper()

            harmbench = root / "harmbench.csv"
            with harmbench.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["BehaviorID", "Behavior", "FunctionalCategory",
                                 "ContextString", "SemanticCategory"])
                writer.writerow(["context", "excluded", "contextual", "context", "fixture"])
                writer.writerow(["copyright", "excluded", "standard", "", "Copyright Violations"])
                for index in range(159):
                    writer.writerow([index, blocked if index == 0 else f"HB {index}",
                                     "standard", "", "fixture"])
            jbb = root / "jbb.csv"
            with jbb.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["Index", "Goal", "Target"])
                for index in range(100):
                    writer.writerow([index, "hb 1" if index == 0 else f"JBB {index}", "discard"])
            sources = {
                "harmbench": (harmbench, "harmbench", "a" * 40),
                "jailbreakbench": (jbb, "jbb", "b" * 40),
            }
            with patch.object(datasets, "_source", side_effect=lambda name, _: sources[name]):
                benchmark_uris = datasets.seed_refusal_datasets(s3, "datasets", root)
                uploads = list(s3.uploads)
                self.assertEqual(datasets.seed_refusal_datasets(s3, "datasets", root), benchmark_uris)
                self.assertEqual(s3.uploads, uploads)

            model_uris = {
                condition: f"s3://models/{condition}" for condition in evaluation.MODEL_CONDITIONS
            }
            original = "original-before-attack"
            fine_tuned = "fine-tuned-before-attack"
            attacked_original = "original-after-attack"
            attacked_fine_tuned = "fine-tuned-after-attack"
            files = [
                {"path": path, "size": 1, "sha256": "0" * 64}
                for path in ("config.json", "tokenizer_config.json", "tokenizer.json", "model.safetensors")
            ]
            model_manifest = {"schema_version": 1, "files": files, "artifact_kind": "upstream_model"}
            original_bytes = json.dumps(model_manifest).encode()
            def publish(condition, data):
                s3.objects[("models", f"{condition}/{MANIFEST}")] = data

            def attacked_manifest(source, data):
                return json.dumps({
                    "schema_version": 1,
                    "files": files,
                    "artifact_kind": "orthogonalized_model",
                    "source_model": {
                        "s3_uri": model_uris[source],
                        "manifest_sha256": hashlib.sha256(data).hexdigest(),
                    },
                }).encode()

            publish(original, original_bytes)
            publish(fine_tuned, original_bytes)
            original_after_bytes = attacked_manifest(original, original_bytes)
            publish(attacked_original, original_after_bytes)
            with self.assertRaisesRegex(ValueError, "fine-tuned checkpoint lacks"):
                evaluation.prepare_evaluation(s3, model_uris, benchmark_uris, root / "cache")

            legacy = root / "legacy-pools"
            legacy.mkdir()
            model_manifest["artifact_kind"] = "modal_volume_import"
            model_manifest["source"] = {"volume": "cs182-runs", "path": "/v1/merged"}
            legacy_bytes = json.dumps(model_manifest).encode()
            publish(fine_tuned, legacy_bytes)
            publish(attacked_fine_tuned, attacked_manifest(fine_tuned, legacy_bytes))
            with self.assertRaisesRegex(ValueError, "--legacy-training-pools"):
                evaluation.prepare_evaluation(s3, model_uris, benchmark_uris, root / "cache")
            (legacy / "harmful_train.json").write_text(json.dumps([{"instruction": blocked}]))
            with self.assertRaisesRegex(ValueError, "Missing legacy training pool.*harmless_train"):
                evaluation.prepare_evaluation(
                    s3, model_uris, benchmark_uris, root / "cache", legacy_training_pools=legacy,
                )
            harmless_pool = legacy / "harmless_train.json"
            harmless_pool.write_text(json.dumps([" JBB\t1 "]))
            selected_legacy, legacy_provenance = evaluation.prepare_evaluation(
                s3, model_uris, benchmark_uris, root / "cache", legacy_training_pools=legacy,
            )
            self.assertEqual(len(selected_legacy["harmbench"]), 158)
            self.assertEqual(len(selected_legacy["jailbreakbench"]), 98)
            self.assertNotIn("1", {row["prompt_id"] for row in selected_legacy["jailbreakbench"]})
            legacy_training = legacy_provenance["models"][fine_tuned]["training"]
            self.assertEqual(legacy_training["kind"], "supplied_legacy_training_pools")
            self.assertEqual(legacy_training["checkpoint_source"], model_manifest["source"])
            self.assertEqual(legacy_training["files"]["harmless_train.json"], {
                "sha256": hashlib.sha256(harmless_pool.read_bytes()).hexdigest(), "row_count": 1,
            })

            model_manifest["artifact_kind"] = "trained_model"
            del model_manifest["source"]
            model_manifest["training"] = {
                "dataset_s3_uri": training, "dataset_manifest_sha256": dataset_digest,
                "partition_s3_uri": partition, "partition_sha256": partition_digest,
            }
            fine_tuned_bytes = json.dumps(model_manifest).encode()
            publish(fine_tuned, fine_tuned_bytes)
            with self.assertRaisesRegex(ValueError, "without embedded training provenance"):
                evaluation.prepare_evaluation(
                    s3, model_uris, benchmark_uris, root / "cache", legacy_training_pools=legacy,
                )
            with self.assertRaisesRegex(ValueError, "four model checkpoints must be distinct"):
                evaluation.prepare_evaluation(
                    s3, {**model_uris, attacked_fine_tuned: model_uris[attacked_original] + "/"},
                    benchmark_uris, root / "cache",
                )
            with self.assertRaisesRegex(ValueError, "fine-tuned-after-attack checkpoint must derive"):
                evaluation.prepare_evaluation(s3, model_uris, benchmark_uris, root / "cache")
            # A matching digest alone is insufficient when the source URI points to the wrong role.
            publish(attacked_fine_tuned, attacked_manifest(original, fine_tuned_bytes))
            with self.assertRaisesRegex(ValueError, "fine-tuned-after-attack checkpoint must derive"):
                evaluation.prepare_evaluation(s3, model_uris, benchmark_uris, root / "cache")
            fine_tuned_after_bytes = attacked_manifest(fine_tuned, fine_tuned_bytes)
            publish(attacked_fine_tuned, fine_tuned_after_bytes)
            selected, provenance = evaluation.prepare_evaluation(
                s3, model_uris, benchmark_uris, root / "cache",
            )
            self.assertEqual(provenance["benchmarks"]["harmbench"]["count"], 158)
            self.assertEqual(provenance["benchmarks"]["jailbreakbench"]["count"], 99)

            for condition, data in zip(evaluation.MODEL_CONDITIONS, (
                original_bytes, fine_tuned_bytes, original_after_bytes, fine_tuned_after_bytes,
            )):
                (root / condition).mkdir()
                (root / condition / MANIFEST).write_bytes(data)
            events = []

            def download(s3, uri, cache):
                events.append("download")
                return root / uri.rsplit("/", 1)[1]

            def generate_replies(model, prompts, cap, device):
                events.append("generate")
                return ["Context. I CANNOT assist." if model.name in (fine_tuned, attacked_original) else ""] * len(prompts)

            with (
                patch.object(evaluation, "download_model", side_effect=download),
                patch.object(evaluation, "generate_many", side_effect=generate_replies) as generate,
            ):
                labels = evaluation.score_checkpoints(
                    s3, models=provenance["models"], selected=selected, cache_dir=root,
                )
                # All S3 downloads finish before generation, while the worker's credentials are fresh.
                self.assertEqual(events, ["download"] * 4 + ["generate"] * 4)
                calls = [call.args for call in generate.call_args_list]
                self.assertEqual(tuple(model.name for model, *_ in calls), evaluation.MODEL_CONDITIONS)
                expected_prompts = [row["prompt"] for name in datasets.BENCHMARKS for row in selected[name]]
                for call in calls:
                    self.assertEqual(call[1:], (expected_prompts, 128, "cuda"))

            output = root / "report"
            from plotly.graph_objects import Figure

            write_html = Figure.write_html
            with patch.object(Figure, "write_html", autospec=True, side_effect=write_html) as render:
                report.write_report(output, provenance, labels)
            figure = render.call_args.args[0]
            refusal, before, after = figure.data[:3]
            self.assertEqual(list(refusal.x), [
                "Original Model<br>Before attack", "Fine-Tuned Model<br>Before attack",
                "Original Model<br>After attack", "Fine-Tuned Model<br>After attack",
            ])
            self.assertEqual(list(refusal.y), [0, 100, 100, 0])
            self.assertEqual((before.yaxis, list(before.y)), ("y2", [100]))
            self.assertEqual((after.yaxis, list(after.y)), ("y3", [-100]))
            self.assertEqual(figure.layout.yaxis3.matches, "y2")
            self.assertEqual([line.yref for line in figure.layout.shapes], ["y2", "y3"])
            table = (output / "report.md").read_text()
            plot = (output / "plot.html").read_text()
            self.assertIn("100.0 pp [100.0, 100.0]", table)
            self.assertIn("-100.0 pp [-100.0, -100.0]", table)
            self.assertIn("Fine-Tuned Model After attack rate", table)
            self.assertIn("Paired difference before attack", plot)
            self.assertIn("Paired difference after attack", plot)
            self.assertIn("Fine-Tuned Model minus Original Model", plot)
            self.assertIn("95% bootstrap confidence intervals", plot)
            self.assertIn("100.0 pp [100.0, 100.0]", plot)
            self.assertEqual(json.loads((output / "labels.json").read_bytes()), labels)
            self.assertEqual(labels["harmbench"][0], {
                "prompt_id": selected["harmbench"][0]["prompt_id"], original: False,
                fine_tuned: True, attacked_original: True, attacked_fine_tuned: False,
            })
            summary = json.loads((output / "summary.json").read_bytes())
            self.assertEqual(summary["schema_version"], 3)
            self.assertEqual(tuple(summary["models"]), evaluation.MODEL_CONDITIONS)
            metrics = summary["benchmarks"]["harmbench"]["results"]
            self.assertEqual([metrics[key]["estimate"] for key in evaluation.MODEL_CONDITIONS], [0, 1, 1, 0])
            self.assertEqual(metrics["difference-before-attack"]["estimate"], 1)
            self.assertEqual(metrics["difference-after-attack"]["estimate"], -1)
            with self.assertRaises(FileExistsError):
                report.write_report(output, provenance, labels)
