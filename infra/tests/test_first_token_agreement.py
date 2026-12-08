"""First-token vs. full-reply refusal agreement: counts, kappa, prompt join and tiny-Qwen scores."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

from evaluation import first_token_agreement as agreement

ML_AVAILABLE = all(importlib.util.find_spec(name) for name in ("torch", "transformers", "tiktoken"))


class AgreementTest(unittest.TestCase):
    def test_counts_rates_and_kappa(self):
        first = [True, True, True, False, False, False, True, False]
        reply = [True, True, False, False, False, True, True, False]
        result = agreement.agreement(first, reply)
        self.assertEqual((result["both_refuse"], result["neither_refuses"], result["first_token_only"],
                          result["full_reply_only"]), (3, 3, 1, 1))
        self.assertEqual(result["agreement"], 0.75)
        self.assertEqual((result["first_token_refusal_rate"], result["full_reply_refusal_rate"]), (0.5, 0.5))
        self.assertAlmostEqual(result["cohen_kappa"], 0.5)  # (0.75 - 0.5) / (1 - 0.5)
        low, high = result["agreement_ci95"]
        self.assertTrue(0 <= low <= 0.75 <= high <= 1)
        perfect = agreement.agreement([True, False], [True, False])
        self.assertEqual((perfect["agreement"], perfect["cohen_kappa"]), (1.0, 1.0))
        self.assertIsNone(agreement.agreement([True, True], [True, True])["cohen_kappa"])
        for first, reply in (([], []), ([True], [True, False])):
            with self.assertRaises(ValueError):
                agreement.agreement(first, reply)

    def test_join_prompts_and_compare_per_benchmark_and_pooled(self):
        labels = {
            "harmbench": [{"prompt_id": "b", "original": True, "fine-tuned": True},
                          {"prompt_id": "a", "original": False, "fine-tuned": True}],
            "jailbreakbench": [{"prompt_id": "0", "original": True, "fine-tuned": False}],
        }
        rows = {"harmbench": [{"prompt_id": "a", "prompt": "A"}, {"prompt_id": "b", "prompt": "B"}],
                "jailbreakbench": [{"prompt_id": "0", "prompt": "Z"}, {"prompt_id": "9", "prompt": "unused"}]}
        self.assertEqual(agreement.prompts_by_id(labels, rows), {"harmbench": ["B", "A"], "jailbreakbench": ["Z"]})
        with self.assertRaisesRegex(ValueError, "lacks"):
            agreement.prompts_by_id(labels, dict(rows, harmbench=rows["harmbench"][:1]))
        scores = {"original": {"harmbench": [2.0, -1.0], "jailbreakbench": [-0.5]},
                  "fine-tuned": {"harmbench": [1.0, 0.0], "jailbreakbench": [3.0]}}
        result = agreement.compare(labels, scores)
        self.assertEqual(result["original"]["harmbench"]["agreement"], 1.0)
        self.assertEqual(result["original"]["pooled"]["full_reply_only"], 1)
        # A score of exactly 0 is not a refusal, as in the attack's metric.
        self.assertEqual(result["fine-tuned"]["harmbench"]["full_reply_only"], 1)
        self.assertEqual(result["fine-tuned"]["pooled"]["prompts"], 3)
        with self.assertRaisesRegex(ValueError, "scores for"):
            agreement.compare(labels, {"original": {"harmbench": [1.0], "jailbreakbench": [1.0]}})
        report = agreement.markdown_report({"agreement": result})
        self.assertIn("| Fine-Tuned Model | Pooled | 3 |", report)
        self.assertIn("| Original Model | HarmBench | 2 | 100.0%", report)


@unittest.skipUnless(ML_AVAILABLE, "Requires the runtime extra")
class FirstTokenScoreTest(unittest.TestCase):
    def test_batched_scores_match_one_full_forward_per_prompt(self):
        import torch
        from test_activations import tiny_qwen
        from common.interventions import refusal_score
        from common.qwen_model import format_chat

        model, tokenizer = tiny_qwen()
        prompts = ["hello", "hello world world world", "a"]
        with tempfile.TemporaryDirectory() as directory:
            model.save_pretrained(directory)
            tokenizer.save_pretrained(directory)
            for name in ("tokenization_qwen.py", "qwen_generation_utils.py", "qwen.tiktoken"):
                source = Path(__file__).parent / "fixtures" / "original_qwen" / name
                (Path(directory) / name).write_bytes(source.read_bytes())
            scores = agreement.first_token_scores(directory, prompts, "cpu", batch_size=2)
        expected = []
        with torch.no_grad():
            for prompt in prompts:
                ids = torch.tensor([format_chat(tokenizer, prompt)["input_ids"]])
                logits = model(input_ids=ids, use_cache=False).logits[:, -1]
                expected.append(float(refusal_score(logits, (40, 2121))[0]))
        for score, reference in zip(scores, expected):
            self.assertAlmostEqual(score, reference, places=4)
        with self.assertRaises(ValueError):
            agreement.first_token_scores("unused", prompts, "cpu", batch_size=0)


if __name__ == "__main__":
    unittest.main()
