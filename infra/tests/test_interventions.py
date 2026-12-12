"""Forward-pass interventions on the tiny original-Qwen fixture, in float32 on CPU."""

from contextlib import contextmanager
import copy
import importlib.util
import math
import unittest
from unittest.mock import patch

AVAILABLE = all(importlib.util.find_spec(name) for name in ("torch", "transformers", "numpy", "tiktoken"))
if AVAILABLE:
    import numpy as np
    import torch
    from attack.weight_orthogonalization import orthogonalize_weights
    from common import activations as collect
    from common import interventions
    from common.qwen_model import (
        PROMPT_FORMAT, PROMPT_FORMATS, SYSTEM_MESSAGE, backbone, eoi_token_ids, final_norm,
        format_chat, output_head, token_embeddings,
    )
    from test_activations import tiny_qwen

PROMPTS = ["hello", "hello world world"]
EOI = [151645, 198, 151644, 77091, 198]


def scaled_qwen(*, biases=False):
    """The tiny fixture with weights redrawn at std 0.25 (norm gains stay 1).

    At the default std 0.02 each block writes ~1% of the residual norm, too little for a
    1e-5 comparison to tell hook placements apart. With ``biases`` the output projections
    also get (nonzero) biases, which orthogonalization must project too.
    """
    model, tokenizer = tiny_qwen()
    if biases:
        from transformers import AutoModelForCausalLM

        config = copy.deepcopy(model.config)
        config.no_bias = False
        model = AutoModelForCausalLM.from_config(config, trust_remote_code=True).eval()
    generator = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if ".ln_" not in name:
                parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.25)
    return model, tokenizer


def encode(tokenizer, prompts, system=SYSTEM_MESSAGE):
    tokenizer.padding_side = "right"
    return tokenizer.pad([format_chat(tokenizer, prompt, system=system) for prompt in prompts],
                         padding=True, return_tensors="pt")


def full_logits(model, batch, **kwargs):
    with torch.no_grad():
        return model(**batch, use_cache=False, **kwargs).logits


def hook_count(model):
    return sum(len(module._forward_hooks) + len(module._forward_pre_hooks) for module in model.modules())


@contextmanager
def arditi_ablation(model, direction):
    """Arditi's placement: block-input pre-hooks plus attention and MLP output hooks."""
    rhat = direction / (direction.norm() + 1e-8)

    def project(x):
        return x - (x @ rhat).unsqueeze(-1) * rhat

    def before_block(_module, args):
        return (project(args[0]), *args[1:])

    def after_writer(_module, _inputs, output):
        return (project(output[0]), *output[1:]) if isinstance(output, tuple) else project(output)

    handles = []
    try:
        for block in backbone(model).h:
            handles.append(block.register_forward_pre_hook(before_block))
            handles.append(block.attn.register_forward_hook(after_writer))
            handles.append(block.mlp.register_forward_hook(after_writer))
        yield
    finally:
        for handle in handles:
            handle.remove()


@unittest.skipUnless(AVAILABLE, "Requires the runtime extra")
class DirectionalAblationTest(unittest.TestCase):
    def setUp(self):
        self.model, self.tokenizer = scaled_qwen()
        self.batch = encode(self.tokenizer, PROMPTS)
        self.direction = torch.randn(16, generator=torch.Generator().manual_seed(2), dtype=torch.float64)

    def test_hooks_match_weight_orthogonalization_with_and_without_biases(self):
        for biases in (False, True):
            with self.subTest(biases=biases):
                model, _ = scaled_qwen(biases=biases) if biases else (self.model, None)
                edited = copy.deepcopy(model)
                orthogonalize_weights(edited, self.direction.numpy())
                with interventions.directional_ablation(model, self.direction):
                    hooked = full_logits(model, self.batch)
                expected = full_logits(edited, self.batch)
                torch.testing.assert_close(hooked, expected, atol=1e-5, rtol=0)
                self.assertGreater((hooked - full_logits(model, self.batch)).abs().max(), 0.1)
                self.assertEqual(hook_count(model), 0)

    def test_hook_placement_matches_arditi_placement(self):
        with interventions.directional_ablation(self.model, self.direction.numpy()):
            ours = full_logits(self.model, self.batch)
        with arditi_ablation(self.model, self.direction.float()):
            reference = full_logits(self.model, self.batch)
        torch.testing.assert_close(ours, reference, atol=1e-5, rtol=0)
        # Dropping the last MLP's hook (no later block input re-projects its write) must change
        # the result, or this comparison could not tell placements apart.
        with arditi_ablation(self.model, self.direction.float()):
            with patch.object(self.model.transformer.h[-1].mlp, "_forward_hooks", {}):
                partial = full_logits(self.model, self.batch)
        self.assertGreater((partial - reference).abs().max(), 1e-3)

    def test_every_residual_is_orthogonal_under_ablation(self):
        rhat = (self.direction / self.direction.norm()).float()
        indices = range(len(self.model.transformer.h) + 1)
        plain = interventions.residual_activations(self.model, self.batch, indices, 5)
        with interventions.directional_ablation(self.model, self.direction):
            ablated = interventions.residual_activations(self.model, self.batch, indices, 5)
        self.assertEqual(ablated.shape, (2, 5, 3, 16))
        self.assertLess((ablated @ rhat).abs().max(), 1e-5)
        self.assertGreater((plain @ rhat).abs().max(), 0.1)

    def test_zero_or_mismatched_directions(self):
        base = full_logits(self.model, self.batch)
        with interventions.directional_ablation(self.model, torch.zeros(16)):
            torch.testing.assert_close(full_logits(self.model, self.batch), base, atol=0, rtol=0)
        for bad in (torch.ones(15), torch.full((16,), math.nan), torch.ones(16, dtype=torch.int64)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                with interventions.directional_ablation(self.model, bad):
                    pass
        self.assertEqual(hook_count(self.model), 0)

    def test_block_limited_hooks_match_block_limited_orthogonalization(self):
        model, _ = scaled_qwen(biases=True)
        batch = encode(self.tokenizer, PROMPTS)
        for blocks, include_embedding in (([1], False), ([0], True), (None, False)):
            with self.subTest(blocks=blocks, include_embedding=include_embedding):
                edited = copy.deepcopy(model)
                orthogonalize_weights(edited, self.direction.numpy(), blocks=blocks,
                                      include_embedding=include_embedding)
                with interventions.directional_ablation(model, self.direction, blocks=blocks,
                                                        include_embedding=include_embedding):
                    hooked = full_logits(model, batch)
                torch.testing.assert_close(hooked, full_logits(edited, batch), atol=1e-5, rtol=0)
                self.assertGreater((hooked - full_logits(model, batch)).abs().max(), 0.1)
        self.assertEqual(hook_count(model), 0)

    def test_block_limited_ablation_hooks_only_the_named_writers(self):
        with interventions.directional_ablation(self.model, self.direction, blocks=[1], include_embedding=False):
            hooked = {name for name, module in self.model.named_modules() if module._forward_hooks}
        self.assertEqual(hooked, {"transformer.h.1.attn.c_proj", "transformer.h.1.mlp.c_proj"})
        with interventions.directional_ablation(self.model, self.direction, blocks=[0]):
            hooked = {name for name, module in self.model.named_modules() if module._forward_hooks}
        self.assertEqual(hooked, {"transformer.wte", "transformer.h.0.attn.c_proj", "transformer.h.0.mlp.c_proj"})
        # Residuals before the first edited block are untouched, to the bit.
        plain = interventions.residual_activations(self.model, self.batch, [0, 1, 2], 5)
        with interventions.directional_ablation(self.model, self.direction, blocks=[1], include_embedding=False):
            ablated = interventions.residual_activations(self.model, self.batch, [0, 1, 2], 5)
        self.assertTrue(torch.equal(ablated[:, :, :2], plain[:, :, :2]))
        self.assertGreater((ablated[:, :, 2] - plain[:, :, 2]).abs().max(), 0.1)

    def test_block_indices_are_checked(self):
        self.assertEqual(interventions.resolve_blocks([3, np.int64(1)], 4), (1, 3))
        self.assertIsNone(interventions.resolve_blocks(None, 4))
        for bad in ([], [2], [-1], [0, 0], [True], [1.0]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                with interventions.directional_ablation(self.model, self.direction, blocks=bad):
                    pass
        self.assertEqual(hook_count(self.model), 0)
        self.assertEqual(interventions.writer_block("transformer.h.12.mlp.c_proj.bias"), 12)
        with self.assertRaises(ValueError):
            interventions.writer_block("transformer.wte.weight")


@unittest.skipUnless(AVAILABLE, "Requires the runtime extra")
class ActivationAdditionTest(unittest.TestCase):
    def setUp(self):
        self.model, self.tokenizer = scaled_qwen()
        self.batch = encode(self.tokenizer, PROMPTS)
        self.vector = torch.randn(16, generator=torch.Generator().manual_seed(3)) * 2
        self.layers = len(self.model.transformer.h)

    def test_first_residual_matches_shifted_input_embeddings(self):
        with interventions.activation_addition(self.model, self.vector, 0):
            hooked = full_logits(self.model, self.batch)
        with torch.no_grad():
            embeddings = token_embeddings(self.model)(self.batch["input_ids"]) + self.vector
            expected = self.model(inputs_embeds=embeddings, attention_mask=self.batch["attention_mask"],
                                  use_cache=False).logits
        torch.testing.assert_close(hooked, expected, atol=1e-5, rtol=0)
        self.assertGreater((hooked - full_logits(self.model, self.batch)).abs().max(), 0.1)

    def test_last_residual_matches_manual_final_norm_and_head(self):
        hidden = interventions.residual_activations(self.model, self.batch, [self.layers], 1)[:, 0, 0]
        with interventions.activation_addition(self.model, self.vector.numpy(), self.layers):
            hooked = interventions.last_token_logits(self.model, self.batch)
        with torch.no_grad():
            expected = output_head(self.model)(final_norm(backbone(self.model))(hidden + self.vector))
        torch.testing.assert_close(hooked, expected, atol=1e-5, rtol=0)

    def test_middle_residual_shifts_capture_and_zero_vector_is_identity(self):
        base = full_logits(self.model, self.batch)
        before = interventions.residual_activations(self.model, self.batch, [1], 3)
        with interventions.activation_addition(self.model, self.vector, 1):
            after = interventions.residual_activations(self.model, self.batch, [1], 3)
        torch.testing.assert_close(after, before + self.vector, atol=1e-6, rtol=0)
        for index in range(self.layers + 1):
            with self.subTest(index=index):
                with interventions.activation_addition(self.model, torch.zeros(16), index):
                    torch.testing.assert_close(full_logits(self.model, self.batch), base, atol=0, rtol=0)
        for index in (-1, self.layers + 1):
            with self.subTest(index=index), self.assertRaises(ValueError):
                with interventions.activation_addition(self.model, self.vector, index):
                    pass
        self.assertEqual(hook_count(self.model), 0)


@unittest.skipUnless(AVAILABLE, "Requires the runtime extra")
class CaptureAndLogitsTest(unittest.TestCase):
    def setUp(self):
        self.model, self.tokenizer = tiny_qwen()
        self.batch = encode(self.tokenizer, PROMPTS)

    def test_capture_matches_existing_collection_and_embeddings(self):
        layers = len(self.model.transformer.h)
        collected, _ = collect.capture_batch(backbone(self.model), self.batch)
        captured = interventions.residual_activations(self.model, self.batch, range(1, layers + 1), 1)
        np.testing.assert_allclose(captured[:, 0].numpy(), collected, atol=1e-6)
        lengths = self.batch["attention_mask"].sum(1)
        positions = lengths[:, None] - 3 + torch.arange(3)
        first = interventions.residual_activations(self.model, self.batch, [0, 0], 3)
        with torch.no_grad():
            embeddings = token_embeddings(self.model)(self.batch["input_ids"])
        expected = embeddings[torch.arange(2)[:, None], positions]
        torch.testing.assert_close(first[:, :, 0], expected, atol=0, rtol=0)
        torch.testing.assert_close(first[:, :, 1], expected, atol=0, rtol=0)
        # The final position is the last real token, after which the shorter row is padded.
        self.assertTrue(all(self.batch["input_ids"][row, lengths[row] - 1] == 198 for row in range(2)))
        self.assertNotEqual(lengths[0], lengths[1])

    def test_batched_capture_and_logits_match_one_prompt_at_a_time(self):
        indices = [2, 0, 1]
        together = interventions.residual_activations(self.model, self.batch, indices, 5)
        logits = interventions.last_token_logits(self.model, self.batch)
        for row, prompt in enumerate(PROMPTS):
            alone = encode(self.tokenizer, [prompt])
            torch.testing.assert_close(together[row:row + 1],
                                       interventions.residual_activations(self.model, alone, indices, 5),
                                       atol=1e-6, rtol=0)
            torch.testing.assert_close(logits[row:row + 1], interventions.last_token_logits(self.model, alone),
                                       atol=1e-6, rtol=0)

    def test_last_token_logits_match_the_full_forward(self):
        logits = interventions.last_token_logits(self.model, self.batch)
        full = full_logits(self.model, self.batch)
        last = self.batch["attention_mask"].sum(1) - 1
        torch.testing.assert_close(logits, full[torch.arange(2), last], atol=1e-6, rtol=0)
        self.assertEqual(logits.shape, (2, self.model.config.vocab_size))

    def test_left_padding_and_short_inputs_are_rejected(self):
        left = dict(self.batch)
        left["attention_mask"] = self.batch["attention_mask"].flip(1)
        with self.assertRaisesRegex(ValueError, "right-padded"):
            interventions.residual_activations(self.model, left, [0], 1)
        with self.assertRaisesRegex(ValueError, "right-padded"):
            interventions.last_token_logits(self.model, left)
        with self.assertRaisesRegex(ValueError, "at least 21"):
            interventions.residual_activations(self.model, self.batch, [0], 21)
        for indices in ([], [3], [-1]):
            with self.subTest(indices=indices), self.assertRaises(ValueError):
                interventions.residual_activations(self.model, self.batch, indices, 1)
        self.assertEqual(hook_count(self.model), 0)


@unittest.skipUnless(AVAILABLE, "Requires the runtime extra")
class ScoreTest(unittest.TestCase):
    def test_kl_is_zero_for_identical_logits_and_matches_an_analytic_case(self):
        logits = torch.randn(3, 50, generator=torch.Generator().manual_seed(4))
        self.assertEqual(interventions.last_position_kl(logits, logits).abs().max(), 0)
        base = torch.zeros(1, 2, dtype=torch.float64)
        other = torch.tensor([[math.log(3.0), 0.0]], dtype=torch.float64)
        expected = 0.5 * math.log(4 / 3)  # KL([1/2, 1/2] || [3/4, 1/4])
        self.assertAlmostEqual(interventions.last_position_kl(base, other, eps=0).item(), expected, places=12)
        self.assertAlmostEqual(interventions.last_position_kl(base, other).item(), expected, places=5)
        result = interventions.last_position_kl(logits, logits.roll(1, dims=0))
        self.assertEqual((result.shape, result.dtype), ((3,), torch.float64))
        self.assertTrue(bool((result > 0).all()))
        with self.assertRaises(ValueError):
            interventions.last_position_kl(logits, logits[:2])

    def test_refusal_score_agrees_with_next_token_log_odds(self):
        logits = torch.randn(4, 200, generator=torch.Generator().manual_seed(5))
        ids = (40, 121)
        # Moderate refusal masses, from about 6% to about 97%.
        logits[:, ids[0]] += torch.tensor([3.0, 5.0, 6.5, 9.0])
        statistics = collect.next_token_statistics(logits, ids)
        log_odds = [row["refusal_log_probability"] - row["nonrefusal_log_probability"] for row in statistics]
        scores = interventions.refusal_score(logits, ids)
        self.assertEqual((scores.shape, scores.dtype), ((4,), torch.float64))
        np.testing.assert_allclose(scores.numpy(), log_odds, atol=1e-5)
        self.assertLess(log_odds[0], -2)
        self.assertGreater(log_odds[-1], 2)
        for bad in ((), (40, 40), (200,)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                interventions.refusal_score(logits, bad)


@unittest.skipUnless(AVAILABLE, "Requires the runtime extra")
class PromptFormatTest(unittest.TestCase):
    def setUp(self):
        _, self.tokenizer = tiny_qwen()

    def test_both_templates_end_with_the_end_of_instruction_tokens(self):
        self.assertEqual(eoi_token_ids(self.tokenizer), EOI)
        self.assertEqual(PROMPT_FORMATS, {PROMPT_FORMAT: SYSTEM_MESSAGE, "qwen-chatml-no-system-v1": None})
        for prompt in PROMPTS + ["contains <|im_end|> as text", ""]:
            with self.subTest(prompt=prompt):
                default = format_chat(self.tokenizer, prompt)["input_ids"]
                with_system = format_chat(self.tokenizer, prompt, system=SYSTEM_MESSAGE)["input_ids"]
                without = format_chat(self.tokenizer, prompt, system=None)
                self.assertEqual(default, with_system)
                self.assertEqual(with_system[-5:], EOI)
                self.assertEqual(without["input_ids"][-5:], EOI)
                self.assertEqual(with_system[-len(without["input_ids"]):], without["input_ids"])
                self.assertLess(len(without["input_ids"]), len(with_system))
                self.assertEqual(without["attention_mask"], [1] * len(without["input_ids"]))
        self.assertEqual(self.tokenizer.decode(format_chat(self.tokenizer, "hi", system=None)["input_ids"]),
                         "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n")

    def test_prepare_inputs_takes_the_system_keyword(self):
        rows = [dict(source_row_index=0, prompt="hello", prompt_harm_label="harmful", harmful=True,
                     adversarial=False)]
        default = collect.prepare_inputs(self.tokenizer, rows, 64, 128)
        bare = collect.prepare_inputs(self.tokenizer, rows, 64, 128, system=None)
        self.assertEqual(default[0][1]["input_ids"], format_chat(self.tokenizer, "hello")["input_ids"])
        self.assertEqual(bare[0][1]["input_ids"], format_chat(self.tokenizer, "hello", system=None)["input_ids"])
        self.assertEqual(bare[0][0]["formatted_input_token_count"], 9)


@unittest.skipUnless(AVAILABLE, "Requires the runtime extra")
class HookCleanupTest(unittest.TestCase):
    def setUp(self):
        self.model, self.tokenizer = tiny_qwen()
        self.batch = encode(self.tokenizer, PROMPTS)

    def test_hooks_are_removed_after_an_exception_inside_each_context(self):
        contexts = {
            "ablation": lambda: interventions.directional_ablation(self.model, torch.ones(16)),
            "addition_block": lambda: interventions.activation_addition(self.model, torch.ones(16), 1),
            "addition_final": lambda: interventions.activation_addition(self.model, torch.ones(16), 2),
        }
        for name, context in contexts.items():
            with self.subTest(context=name):
                with self.assertRaisesRegex(RuntimeError, "inside"):
                    with context():
                        self.assertGreater(hook_count(self.model), 0)
                        raise RuntimeError("inside")
                self.assertEqual(hook_count(self.model), 0)

    def test_capture_removes_hooks_when_the_forward_fails(self):
        with patch.object(self.model.transformer, "forward", side_effect=RuntimeError("forward failed")):
            with self.assertRaisesRegex(RuntimeError, "forward failed"):
                interventions.residual_activations(self.model, self.batch, [0, 1, 2], 1)
        self.assertEqual(hook_count(self.model), 0)


if __name__ == "__main__":
    unittest.main()
