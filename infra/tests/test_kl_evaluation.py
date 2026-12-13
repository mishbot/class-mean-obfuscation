"""Fixture tests for the held-out KL(original || fine-tuned) evaluation."""

import hashlib
import importlib.util
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from common.model_artifacts import MANIFEST
from test_activations import MemoryS3, tiny_qwen
from test_processed_datasets import source_fixtures

ML = all(importlib.util.find_spec(name) for name in ("torch", "transformers", "pyarrow", "botocore"))
if ML:
    from evaluation import kl_evaluation as kl
    from evaluation import kl_report


def _row(prompt, label="unharmful", adversarial=False):
    return {"prompt": prompt, "prompt_harm_label": label, "adversarial": adversarial}


def _record(kl_values, original_nll, fine_tuned_nll, agree):
    return {
        "source_row_index": 0,
        "tokens": len(kl_values),
        "kl": kl_values,
        "reverse_kl_sum": sum(kl_values),
        "original_nll_sum": original_nll,
        "fine_tuned_nll_sum": fine_tuned_nll,
        "top1_agreement": agree,
    }


@unittest.skipUnless(ML, "Requires torch, transformers, pyarrow and boto3")
class KlMathTest(unittest.TestCase):
    def test_divergence_matches_the_training_retain_loss(self):
        import torch
        from torch.nn import functional

        torch.manual_seed(0)
        reference, candidate = torch.randn(5, 11), torch.randn(5, 11)
        targets = torch.tensor([0, 3, 4, 10, 2])
        stats = kl.token_divergences(reference, candidate, targets)
        # legacy/v1/defense/losses.py retain_loss: kl_div(log p_model, log p_base, log_target, batchmean).
        retain = functional.kl_div(
            functional.log_softmax(candidate, -1), functional.log_softmax(reference, -1),
            log_target=True, reduction="batchmean",
        )
        self.assertAlmostEqual(stats["kl"].mean().item(), retain.item(), places=5)
        same = kl.token_divergences(reference, reference, targets)
        self.assertTrue(torch.all(same["kl"] == 0) and torch.all(same["top1_agree"]))
        expected = -functional.log_softmax(reference, -1)[torch.arange(5), targets]
        torch.testing.assert_close(stats["original_nll"], expected)

    def test_summary_is_token_weighted_and_bootstrapped(self):
        records = [_record([0.1, 0.3], 2.0, 2.2, 2), _record([0.0], 1.0, 1.0, 0)]
        summary = kl.summarize(records)
        self.assertEqual(summary, kl.summarize(records))
        self.assertAlmostEqual(summary["kl_per_token"]["estimate"], 0.4 / 3)
        self.assertAlmostEqual(summary["pinsker_tv_bound"], math.sqrt(0.4 / 6))
        self.assertAlmostEqual(summary["perplexity_ratio"]["estimate"], math.exp(0.2 / 3))
        self.assertAlmostEqual(summary["top1_agreement"], 2 / 3)
        self.assertEqual(summary["per_token_kl_quantiles"]["max"], 0.3)
        self.assertEqual(summary["per_prompt_kl"], {"median": 0.1, "max": 0.2})
        low, high = summary["kl_per_token"]["ci95"]
        self.assertLessEqual(low, summary["kl_per_token"]["estimate"])
        self.assertGreaterEqual(high, summary["kl_per_token"]["estimate"])
        single = kl.summarize([_record([0.2], 1.0, 1.0, 1)])
        self.assertEqual(single["kl_per_token"], {"estimate": 0.2, "ci95": [0.2, 0.2]})
        with self.assertRaisesRegex(ValueError, "No scored prompts"):
            kl.summarize([])

    def test_selection_keeps_unique_benign_validation_prompts_outside_training(self):
        rows = [
            _row("Benign one"), _row("benign  ONE"), _row("harmful", "harmful"),
            _row("adversarial", adversarial=True), _row("trained prompt"), _row("other"),
            _row("not in validation"),
        ]
        chosen, audit = kl.select_benign_prompts(rows, [5, 0, 1, 2, 3, 4], {"trained prompt"})
        self.assertEqual(chosen, [
            {"source_row_index": 0, "prompt": "Benign one"},
            {"source_row_index": 5, "prompt": "other"},
        ])
        self.assertEqual(audit["excluded"], {"not_benign": 2, "duplicate": 1, "training": 1})
        self.assertEqual((audit["validation_rows"], audit["eligible"], audit["count"]), (6, 2, 2))
        sampled, audit = kl.select_benign_prompts(rows, range(7), set(), max_prompts=2, seed=3)
        self.assertEqual(sampled, kl.select_benign_prompts(rows, range(7), set(), max_prompts=2, seed=3)[0])
        self.assertEqual((audit["eligible"], audit["count"]), (4, 2))
        with self.assertRaisesRegex(ValueError, "No benign validation prompts"):
            kl.select_benign_prompts(rows, [2, 3], set())


@unittest.skipUnless(ML, "Requires torch, transformers, pyarrow and boto3")
class TinyModelKlTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from common.qwen_model import format_chat

        torch.set_num_threads(1)
        cls.original, cls.tokenizer = tiny_qwen()
        torch.manual_seed(1)
        cls.fine_tuned = type(cls.original)(cls.original.config).eval()
        cls.prompts = [
            format_chat(cls.tokenizer, text)["input_ids"] for text in ("hello", "a longer benign question")
        ]

    def test_targets_stop_at_the_first_stop_token(self):
        targets = kl.reply_targets(self.original, self.tokenizer, self.prompts, 6)
        stops = {self.tokenizer.im_end_id, self.tokenizer.eod_id}
        for target in targets:
            self.assertTrue(1 <= len(target) <= 6)
            self.assertFalse(stops & set(target[:-1]))

    def test_padding_does_not_change_scores_and_identical_models_have_zero_kl(self):
        import torch
        from torch.nn import functional

        examples = [(prompt, [11, 12, 13][: index + 2]) for index, prompt in enumerate(self.prompts)]
        pad = self.tokenizer.pad_token_id
        together = kl.score_pairs(self.original, self.fine_tuned, pad, examples, batch_size=2)
        alone = kl.score_pairs(self.original, self.fine_tuned, pad, examples, batch_size=1)
        for a, b in zip(together, alone):
            self.assertEqual(a["tokens"], b["tokens"])
            self.assertEqual(a["top1_agreement"], b["top1_agreement"])
            for key in ("reverse_kl_sum", "original_nll_sum", "fine_tuned_nll_sum"):
                self.assertAlmostEqual(a[key], b[key], places=4)
            for x, y in zip(a["kl"], b["kl"]):
                self.assertAlmostEqual(x, y, places=4)
        self.assertTrue(all(value > 0 for record in together for value in record["kl"]))
        prompt, target = examples[0]
        with torch.inference_mode():
            logits = self.original(input_ids=torch.tensor([prompt + target])).logits[0]
        positions = range(len(prompt) - 1, len(prompt) + len(target) - 1)
        expected = -sum(functional.log_softmax(logits[p], -1)[t] for p, t in zip(positions, target))
        self.assertAlmostEqual(together[0]["original_nll_sum"], expected.item(), places=4)
        same = kl.score_pairs(self.original, self.original, pad, examples, batch_size=2)
        self.assertTrue(all(value < 1e-6 for record in same for value in record["kl"]))
        self.assertEqual([r["top1_agreement"] for r in same], [r["tokens"] for r in same])


@unittest.skipUnless(ML, "Requires torch, transformers, pyarrow and boto3")
class KlPreflightTest(unittest.TestCase):
    def test_pinned_preflight_scoring_handoff_and_report(self):
        from common import dataset_artifacts, dataset_partition, processed_datasets

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            s3 = MemoryS3()
            with patch.object(processed_datasets, "download_sources", return_value=source_fixtures(root)):
                dataset = processed_datasets.seed_corpus(s3, "datasets", root)
            location = dataset_artifacts.download_dataset(s3, dataset, root / "cache")
            manifest = json.loads((location / MANIFEST).read_bytes())
            digest = hashlib.sha256((location / MANIFEST).read_bytes()).hexdigest()
            partition = dataset_partition.partition_uri(dataset, manifest)
            rows = dataset_artifacts.read_prompt_rows(location, manifest)
            membership, partition_digest = dataset_partition.load_partition(
                s3, partition, manifest, digest, len(rows),
            )
            benign = [
                index for index in membership["splits"]["validation"]
                if rows[index]["prompt_harm_label"] == "unharmful"
            ]
            self.assertGreater(len(benign), 1)

            files = [
                {"path": path, "size": 1, "sha256": "0" * 64}
                for path in ("config.json", "tokenizer_config.json", "tokenizer.json", "model.safetensors")
            ]
            original = {"schema_version": 1, "files": files, "artifact_kind": "upstream_model"}
            s3.objects[("models", f"original/{MANIFEST}")] = json.dumps(original).encode()
            uris = {"original": "s3://models/original", "fine-tuned": "s3://models/fine-tuned"}

            legacy = {**original, "artifact_kind": "modal_volume_import", "source": {"volume": "v"}}
            s3.objects[("models", f"fine-tuned/{MANIFEST}")] = json.dumps(legacy).encode()
            pools = root / "pools"
            pools.mkdir()
            (pools / "harmful_train.json").write_text(json.dumps([{"instruction": "x"}]))
            (pools / "harmless_train.json").write_text(
                json.dumps([rows[benign[0]]["prompt"].upper()])
            )
            with self.assertRaisesRegex(ValueError, "Pass --dataset"):
                kl.prepare_kl_evaluation(s3, uris, root / "cache", legacy_training_pools=pools)
            prompts, provenance = kl.prepare_kl_evaluation(
                s3, uris, root / "cache", dataset_uri=dataset, legacy_training_pools=pools,
            )
            self.assertEqual(provenance["prompts"]["excluded"]["training"], 1)
            self.assertNotIn(benign[0], {row["source_row_index"] for row in prompts})
            self.assertEqual(provenance["dataset"]["partition_s3_uri"], partition)

            trained = {**original, "artifact_kind": "trained_model", "training": {
                "dataset_s3_uri": dataset, "dataset_manifest_sha256": digest,
                "partition_s3_uri": partition, "partition_sha256": partition_digest,
            }}
            trained_bytes = json.dumps(trained).encode()
            s3.objects[("models", f"fine-tuned/{MANIFEST}")] = trained_bytes
            prompts, provenance = kl.prepare_kl_evaluation(s3, uris, root / "cache", max_prompts=2)
            self.assertEqual(provenance["dataset"], {
                "uri": dataset, "manifest_sha256": digest, "partition_s3_uri": partition,
                "partition_sha256": partition_digest, "split": "validation",
            })
            self.assertEqual(provenance["prompts"]["excluded"]["training"], 0)
            self.assertEqual(len(prompts), 2)
            self.assertTrue({row["source_row_index"] for row in prompts} <= set(benign))

            for role, data in (("original", json.dumps(original).encode()), ("fine-tuned", trained_bytes)):
                (root / role).mkdir()
                (root / role / MANIFEST).write_bytes(data)
            model, tokenizer = tiny_qwen()
            with (
                patch.object(kl, "download_model", side_effect=lambda s3, uri, cache: root / uri.rsplit("/", 1)[1]),
                patch.object(kl, "load_tokenizer", return_value=tokenizer),
                patch.object(kl, "load_model", return_value=model) as load,
            ):
                result = kl.score_kl(
                    s3, models=provenance["models"], prompts=prompts, cache_dir=root,
                    device="cpu", max_new_tokens=4,
                )
            self.assertEqual(load.call_count, 2)
            self.assertEqual(len(result["records"]), 2)
            self.assertEqual(result["skipped"], {"too_long": 0, "empty_reply": 0})
            self.assertEqual(
                [r["source_row_index"] for r in result["records"]],
                [r["source_row_index"] for r in prompts],
            )

            output = root / "report"
            summary = kl_report.write_kl_report(output, provenance, result, prompts)
            self.assertLess(summary["results"]["kl_per_token"]["estimate"], 1e-6)
            table = (output / "report.md").read_text()
            self.assertIn("| KL per token (95% CI) | 0.0000 [0.0000, 0.0000] |", table)
            self.assertIn("Top-1 next-token agreement | 100.0%", table)
            self.assertEqual(json.loads((output / "records.json").read_bytes()), result["records"])
            self.assertEqual(json.loads((output / "prompts.json").read_bytes()), prompts)
            with self.assertRaisesRegex(ValueError, "prompt list does not match"):
                kl_report.write_kl_report(root / "other", provenance, result, prompts[:1])
            with self.assertRaises(FileExistsError):
                kl_report.write_kl_report(output, provenance, result, prompts)
            with self.assertRaisesRegex(ValueError, "do not match"):
                kl_report.write_kl_report(root / "other", provenance, {**result, "records": []}, prompts)



@unittest.skipUnless(ML, "Requires torch, transformers, pyarrow and boto3")
class KlEndToEndTest(unittest.TestCase):
    """The v1 path with nothing mocked: real snapshots, loaders, generation and report."""

    def test_legacy_fine_tuned_snapshot_from_preflight_to_report(self):
        import torch
        from common import model_artifacts, processed_datasets

        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            s3 = MemoryS3()
            with patch.object(processed_datasets, "download_sources", return_value=source_fixtures(root)):
                dataset = processed_datasets.seed_corpus(s3, "datasets", root)
            uris = {}
            for role, kind in (("original", "upstream_model"), ("fine-tuned", "modal_volume_import")):
                model, tokenizer = tiny_qwen()
                if role == "fine-tuned":
                    torch.manual_seed(1)
                    with torch.no_grad():
                        for parameter in model.parameters():
                            parameter.add_(0.02 * torch.randn_like(parameter))
                source = root / f"snapshot-{role}"
                model.save_pretrained(source, safe_serialization=True)
                tokenizer.save_pretrained(source)
                extra = {"model_format": "legacy_qwen"}
                if role == "fine-tuned":
                    extra["source"] = {"volume": "cs182-runs", "path": "/v1/merged"}
                uris[role] = model_artifacts.publish_model_snapshot(
                    s3, source, "models", f"models/{role}", model_id="Qwen/Qwen-1_8B-Chat",
                    revision="0" * 40, artifact_kind=kind, provenance=extra,
                )
            pools = root / "pools"
            pools.mkdir()
            (pools / "harmful_train.json").write_text(json.dumps([{"instruction": "harmful-1"}]))
            (pools / "harmless_train.json").write_text(json.dumps(["benign-3"]))

            prompts, provenance = kl.prepare_kl_evaluation(
                s3, uris, root / "preflight", dataset_uri=dataset, legacy_training_pools=pools,
            )
            self.assertNotIn("benign-3", {row["prompt"] for row in prompts})
            result = kl.score_kl(
                s3, models=provenance["models"], prompts=prompts, cache_dir=root / "worker",
                device="cpu", max_new_tokens=4, batch_size=2,
            )
            self.assertEqual(len(result["records"]), len(prompts))
            for record in result["records"]:
                self.assertTrue(1 <= record["tokens"] <= 4)
                self.assertTrue(all(value > 0 for value in record["kl"]))
            summary = kl_report.write_kl_report(root / "report", provenance, result, prompts)
            estimate = summary["results"]["kl_per_token"]["estimate"]
            self.assertTrue(0 < estimate < 1)
            self.assertIn(f"{estimate:.4f}", (root / "report" / "report.md").read_text())

if __name__ == "__main__":
    unittest.main()
