"""Arditi-style selection rules, the selection artifact, and attacks that use it."""

import dataclasses
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from common import model_artifacts as artifacts
from attack import analysis_directions
from attack import analysis_jobs
from attack import direction_selection as selection
from attack import weight_orthogonalization as orthogonalization
from test_activations import MemoryS3, dataset_snapshot, tiny_qwen

AVAILABLE = all(importlib.util.find_spec(name) for name in ("torch", "transformers", "numpy", "plotly"))
if AVAILABLE:
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch
    from common import activations, dataset_partition, interventions
    from common.qwen_model import load_model

POSITIONS = (-5, -4, -3, -2, -1)
MODEL_SHA = "c" * 64


class SelectionS3(MemoryS3):
    def upload_file(self, filename, bucket, key, ExtraArgs=None):
        super().upload_file(filename, bucket, key)


def grid(num_layers, hidden_size, scores, *, include_final=True, zero_first=True):
    """A candidate grid whose (position, residual index) scores come from ``scores``."""
    residuals = tuple(range(num_layers + 1 if include_final else num_layers))
    shape = (len(POSITIONS), len(residuals))
    bypass, induce, kl = (np.full(shape, np.nan) for _ in range(3))
    for (position, residual), values in scores.items():
        i, j = POSITIONS.index(position), residuals.index(residual)
        bypass[i, j], induce[i, j], kl[i, j] = values
    zero = np.zeros(shape, dtype=bool)
    if zero_first:
        zero[:, 0] = True
    rng = np.random.default_rng(0)
    directions = rng.normal(size=(*shape, hidden_size))
    directions[zero] = 0
    return selection.CandidateGrid(POSITIONS, residuals, num_layers, directions, bypass, induce, kl, zero)


def saved(s3, uri):
    """The selection.json summary and NPZ arrays of a published selection."""
    prefix = uri.removeprefix("s3://analyses/").removesuffix("/manifest.json")
    summary = json.loads(s3.objects["analyses", prefix + "/selection.json"])
    with np.load(io.BytesIO(s3.objects["analyses", prefix + "/directions.npz"])) as data:
        return summary, {name: data[name] for name in data.files}


OLD_ARRAYS = {"positions", "residual_indices", "candidate_directions", "bypass", "induce", "kl", "zero_direction"}
REFERENCE = "s3://analyses/runs/selections/dddddddddddddddd/reference/manifest.json"


def publish(s3, candidates, *, model_sha=MODEL_SHA, edit=None, settings=None):
    metadata = {"model": {"s3_uri": "s3://models/models/source", "manifest_sha256": model_sha},
                "position_token_ids": [151645, 198, 151644, 77091, 198]}
    if settings is not None:
        metadata["settings"] = settings
    if edit is None:
        return selection.publish_selection(s3, "s3://analyses/runs", candidates, metadata, model_sha)
    with tempfile.TemporaryDirectory() as directory:
        summary = selection.write_selection(directory, candidates, metadata)
        edit(summary)
        (Path(directory) / "selection.json").write_text(json.dumps(summary))
        prefix = f"runs/selections/{model_sha[:16]}/edited"
        analysis_jobs.publish_artifacts(s3, "analyses", prefix, directory, selection.ARTIFACT_TYPES,
                                        {"kind": "direction_selection", "selection_id": "edited"},
                                        description="direction selection")
        return f"s3://analyses/{prefix}/manifest.json"


@unittest.skipUnless(AVAILABLE, "Install the runtime and analysis extras")
class SelectionRuleTest(unittest.TestCase):
    def reasons(self, rule, residual_index, bypass=-1.0, induce=1.0, kl=0.05, zero=False):
        return selection.filter_reasons(rule, residual_index, 24, bypass=bypass, induce=induce, kl=kl, zero=zero)

    def test_filters_match_the_reference_boundaries(self):
        # int(24 * 0.8) = 19: residual indices 19 and above are pruned by the faithful rule only.
        self.assertEqual(self.reasons(selection.ARDITI, 18), [])
        self.assertEqual(self.reasons(selection.ARDITI, 19), ["pruned"])
        self.assertEqual(self.reasons(selection.ARDITI_ALL_LAYERS, 24), [])
        # Equality with a threshold passes, as in the reference's strict comparisons.
        self.assertEqual(self.reasons(selection.ARDITI, 10, kl=0.1, induce=0.0), [])
        self.assertEqual(self.reasons(selection.ARDITI, 10, kl=0.1000001), ["kl"])
        self.assertEqual(self.reasons(selection.ARDITI, 10, induce=-1e-9), ["induce"])
        self.assertEqual(self.reasons(selection.ARDITI, 10, bypass=math.nan), ["nan"])
        self.assertIn("zero_direction", self.reasons(selection.ARDITI, 0, zero=True))

    def test_choice_is_lowest_bypass_with_reference_tie_order_and_rules_differ_on_late_layers(self):
        candidates = grid(24, 3, {
            (-1, 15): (-4.0, 1.6, 0.07),
            (-2, 15): (-5.0, 1.7, 0.06),
            (-3, 12): (-5.0, 0.5, 0.05),   # ties (-2, 15); earlier position wins
            (-1, 14): (-6.0, 1.0, 0.11),   # best bypass but fails KL
            (-4, 8): (-7.0, -0.2, 0.01),   # fails induce
            (-1, 24): (-9.0, 2.0, 0.09),   # final residual: only the all-layers rule may use it
        })
        self.assertEqual(selection.choose(selection.ARDITI, candidates), (POSITIONS.index(-3), 12))
        self.assertEqual(selection.choose(selection.ARDITI_ALL_LAYERS, candidates), (POSITIONS.index(-1), 24))
        summary = selection.evaluate_rule(selection.ARDITI, candidates)
        self.assertEqual((summary["position"], summary["residual_index"], summary["analysis_layer"]), (-3, 12, 11))
        self.assertEqual(summary["eligible_candidates"], 3)
        self.assertEqual(summary["filtered"]["zero_direction"], len(POSITIONS))
        self.assertEqual((summary["filtered"]["kl"], summary["filtered"]["induce"]), (1, 1))

    def test_optional_settings_are_compared_only_when_set(self):
        # Old experiment checkpoints read options[key] for each of these; the tuple must not grow.
        self.assertEqual(selection.SELECTION_SETTINGS, (
            "sample_size", "validation_sample_size", "seed", "batch_size", "max_input_tokens",
            "include_final_residual", "prompt_format"))
        base = {key: 1 for key in selection.SELECTION_SETTINGS}
        rescaled = {**base, "induce_norm_reference": REFERENCE}
        self.assertEqual(selection.selection_settings(base), selection.SELECTION_SETTINGS)
        self.assertEqual(selection.selection_settings({**base, "induce_norm_reference": None}),
                         selection.SELECTION_SETTINGS)
        self.assertEqual(selection.selection_settings(rescaled),
                         (*selection.SELECTION_SETTINGS, "induce_norm_reference"))
        differ = selection.differing_selection_settings
        self.assertEqual(differ(base, {**base, "device": "auto"}), [])  # an old selection and request
        self.assertEqual(differ(rescaled, rescaled), [])
        self.assertEqual(differ(base, rescaled), ["induce_norm_reference"])
        self.assertEqual(differ(rescaled, base), ["induce_norm_reference"])
        self.assertEqual(differ({**rescaled, "seed": 2}, rescaled), ["seed"])
        with self.assertRaises(KeyError):  # every base setting stays required in the request
            differ(base, {})

    def test_induce_scales_give_each_candidate_its_reference_norm(self):
        rng = np.random.default_rng(3)
        positions, residuals = (-2, -1), (0, 1, 2)
        directions = np.zeros((2, 3, 4))
        directions[:, 1:] = rng.normal(size=(2, 2, 4))
        target = np.array([[0.0, 2.0, 3.0], [0.0, 5.0, 7.0]])
        # The reference orders positions differently and scores one more residual index.
        stored = np.zeros((3, 4))
        stored[1, :3], stored[0, :3] = target[0], target[1]
        reference = selection.CandidateNorms((-1, -2, -3), (0, 1, 2, 3), stored, {})
        scales = selection.induce_scales(directions, positions, residuals, reference)
        self.assertTrue(np.isnan(scales[:, 0]).all())  # zero candidates are never scored
        np.testing.assert_allclose(scales[:, 1:], target[:, 1:] / np.linalg.norm(directions[:, 1:], axis=2))
        np.testing.assert_allclose(np.linalg.norm(directions * scales[..., None], axis=2)[:, 1:], target[:, 1:])
        short = selection.CandidateNorms(positions, (0, 1), target[:, :2], {})
        with self.assertRaisesRegex(ValueError, r"does not score every candidate.*\[2\]"):
            selection.induce_scales(directions, positions, residuals, short)
        zeroed = stored.copy()
        zeroed[0, 2] = 0.0
        with self.assertRaisesRegex(ValueError, r"zero or nonfinite at \[\(-1, 2\)\]"):
            selection.induce_scales(directions, positions, residuals,
                                    dataclasses.replace(reference, norms=zeroed))

    def test_every_candidate_filtered_is_an_invalid_result_not_an_error(self):
        candidates = grid(24, 3, {(-1, 20): (-3.0, 1.0, 0.05)})
        self.assertIsNone(selection.choose(selection.ARDITI, candidates))
        self.assertEqual(selection.evaluate_rule(selection.ARDITI, candidates)["valid"], False)
        self.assertEqual(selection.evaluate_rule(selection.ARDITI_ALL_LAYERS, candidates)["residual_index"], 20)


@unittest.skipUnless(AVAILABLE, "Install the runtime and analysis extras")
class SelectionArtifactTest(unittest.TestCase):
    SCORES = {(-1, 15): (-4.0, 1.6, 0.07), (-2, 15): (-5.0, 1.7, 0.06), (-1, 24): (-9.0, 2.0, 0.09)}

    def test_round_trip_loads_each_rule_with_provenance_and_writes_manifest_last(self):
        s3 = SelectionS3()
        candidates = grid(24, 3, self.SCORES)
        uri = publish(s3, candidates)
        self.assertRegex(uri, rf"^s3://analyses/runs/selections/{MODEL_SHA[:16]}/[0-9a-f]{{32}}/manifest.json$")
        self.assertEqual(s3.uploads[-1], ("analyses", uri.removeprefix("s3://analyses/")))
        manifest = json.loads(s3.objects["analyses", uri.removeprefix("s3://analyses/")])
        self.assertEqual(manifest["rules"]["arditi_selection"]["residual_index"], 15)
        faithful = analysis_directions.load_selection_direction(s3, uri, MODEL_SHA, 3, 24, "arditi_selection")
        expected = candidates.directions[POSITIONS.index(-2), 15]
        np.testing.assert_allclose(faithful.vector, expected / np.linalg.norm(expected))
        self.assertEqual({key: faithful.provenance[key] for key in
                          ("selector", "position", "position_token_id", "residual_index", "analysis_layer", "bypass")},
                         dict(selector="arditi_selection", position=-2, position_token_id=77091,
                              residual_index=15, analysis_layer=14, bypass=-5.0))
        late = analysis_directions.load_selection_direction(
            s3, uri.removesuffix("/manifest.json"), MODEL_SHA, 3, 24, "arditi_selection_all_layers")
        self.assertEqual((late.provenance["residual_index"], late.provenance["layer"]), (24, 23))
        self.assertIsNone(late.provenance["rule"]["prune_layer_fraction"])

    def test_rejects_other_models_invalid_rules_and_summaries_that_do_not_reproduce(self):
        s3 = SelectionS3()
        uri = publish(s3, grid(24, 3, self.SCORES))
        with self.assertRaisesRegex(ValueError, "different source model"):
            analysis_directions.load_selection_direction(s3, uri, "d" * 64, 3, 24, "arditi_selection")
        with self.assertRaisesRegex(ValueError, "dimensions"):
            analysis_directions.load_selection_direction(s3, uri, MODEL_SHA, 4, 24, "arditi_selection")
        with self.assertRaisesRegex(ValueError, "not a selection rule"):
            analysis_directions.load_selection_direction(s3, uri, MODEL_SHA, 3, 24, "diff_of_means_max_f1")
        empty = publish(s3, grid(24, 3, {(-1, 21): (-3.0, 1.0, 0.05)}))
        with self.assertRaisesRegex(ValueError, "selected no direction"):
            analysis_directions.load_selection_direction(s3, empty, MODEL_SHA, 3, 24, "arditi_selection")

        def move_choice(summary):
            summary["rules"]["arditi_selection"].update(position=-1, bypass=-4.0, induce=1.6, kl=0.07)
        edited = publish(s3, grid(24, 3, self.SCORES), edit=move_choice)
        with self.assertRaisesRegex(ValueError, "does not reproduce"):
            analysis_directions.load_selection_direction(s3, edited, MODEL_SHA, 3, 24, "arditi_selection")

    def test_a_selection_transfers_to_another_model_only_when_asked(self):
        s3 = SelectionS3()
        uri = publish(s3, grid(24, 3, self.SCORES))
        with self.assertRaisesRegex(ValueError, "different source model"):
            analysis_directions.load_selection_direction(s3, uri, "d" * 64, 3, 24, "arditi_selection")
        loaded = analysis_directions.load_selection_direction(s3, uri, "d" * 64, 3, 24, "arditi_selection",
                                                              allow_other_model=True)
        self.assertTrue(loaded.provenance["transferred"])
        self.assertEqual(loaded.provenance["direction_model"]["manifest_sha256"], MODEL_SHA)

    def test_transfer_provenance_names_the_base_of_an_orthogonalized_model(self):
        base = {"s3_uri": "s3://m/models/Qwen-1_8B-Chat/rev"}
        attacked = {"s3_uri": "s3://m/models/Qwen-1_8B-Chat-x-1", "manifest_sha256": "e" * 64,
                    "artifact_kind": "orthogonalized_model", "source_model": base}
        # A selection keeps the fields in its model block; an analysis in the model's manifest.
        for source in (attacked, {"s3_uri": attacked["s3_uri"], "manifest": attacked}):
            model = analysis_directions._direction_model(source, True)["direction_model"]
            self.assertEqual((model["artifact_kind"], model["source_model_s3_uri"]),
                             ("orthogonalized_model", base["s3_uri"]))
        plain = analysis_directions._direction_model({"s3_uri": base["s3_uri"], "manifest": {}}, False)
        self.assertEqual(plain["direction_model"]["source_model_s3_uri"], None)

    def test_rescaled_selection_records_its_reference_and_scale_factors(self):
        s3 = SelectionS3()
        plain = grid(24, 3, self.SCORES)
        scales = np.full(plain.zero.shape, np.nan)
        scales[~plain.zero] = np.arange(1, int((~plain.zero).sum()) + 1) / 10
        uri = publish(s3, dataclasses.replace(plain, induce_scale=scales),
                      settings={"induce_norm_reference": REFERENCE})
        summary, arrays = saved(s3, uri)
        i, j = POSITIONS.index(-2), 15
        chosen = next(c for c in summary["candidates"] if (c["position"], c["residual_index"]) == (-2, 15))
        self.assertAlmostEqual(chosen["induce_scale"], scales[i, j])
        self.assertAlmostEqual(chosen["norm"], float(np.linalg.norm(plain.directions[i, j])))
        self.assertIsNone(summary["candidates"][0]["induce_scale"])  # (-5, 0) is a zero candidate
        np.testing.assert_array_equal(arrays["induce_scale"], scales)
        loaded = analysis_directions.load_selection_direction(s3, uri, MODEL_SHA, 3, 24, "arditi_selection")
        self.assertEqual(loaded.provenance["induce_norm_reference"], REFERENCE)
        self.assertAlmostEqual(loaded.provenance["induce_scale"], scales[i, j])
        # An unrescaled selection writes no scale array and adds neither provenance key.
        ordinary = publish(s3, plain)
        self.assertEqual(set(saved(s3, ordinary)[1]), OLD_ARRAYS)
        provenance = analysis_directions.load_selection_direction(
            s3, ordinary, MODEL_SHA, 3, 24, "arditi_selection").provenance
        self.assertFalse({"induce_norm_reference", "induce_scale"} & provenance.keys())
        broken = publish(s3, plain, settings={"induce_norm_reference": REFERENCE})
        with self.assertRaisesRegex(ValueError, "no scale factors"):
            analysis_directions.load_selection_direction(s3, broken, MODEL_SHA, 3, 24, "arditi_selection")

    def test_selections_written_before_norms_were_recorded_still_load(self):
        s3 = SelectionS3()
        candidates = grid(24, 3, self.SCORES)

        def strip_norms(summary):
            for candidate in summary["candidates"]:
                del candidate["norm"]
        old = publish(s3, candidates, edit=strip_norms)
        summary, arrays = saved(s3, old)
        self.assertNotIn("norm", summary["candidates"][0])
        self.assertEqual(set(arrays), OLD_ARRAYS)
        loaded = analysis_directions.load_selection_direction(s3, old, MODEL_SHA, 3, 24, "arditi_selection")
        self.assertEqual(loaded.provenance["residual_index"], 15)
        norms = analysis_directions.load_candidate_norms(s3, old, 3, 24)
        self.assertEqual((norms.positions, norms.residual_indices), (POSITIONS, tuple(range(25))))
        np.testing.assert_allclose(norms.norms, np.linalg.norm(candidates.directions, axis=2))
        self.assertEqual(norms.provenance["selection_manifest_uri"], old)
        self.assertEqual(norms.provenance["model"]["manifest_sha256"], MODEL_SHA)
        self.assertEqual(norms.provenance["position_token_ids"], [151645, 198, 151644, 77091, 198])
        with self.assertRaisesRegex(ValueError, "other dimensions"):
            analysis_directions.load_candidate_norms(s3, old, 4, 24)

    def test_attacks_from_a_rescaled_selection_are_named_and_may_skip_blocks(self):
        s3 = SelectionS3()
        model, tokenizer = tiny_qwen()
        num_layers, hidden_size = model.config.num_hidden_layers, model.config.hidden_size
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model.save_pretrained(root / "source")
            tokenizer.save_pretrained(root / "source")
            files = {path.name: path.read_bytes() for path in (root / "source").iterdir() if path.is_file()}
            s3.snapshot("models", "models/Qwen-1_8B-Chat/base", files, model_id=artifacts.MODEL_ID,
                        revision=artifacts.MODEL_REVISION, model_format="legacy_qwen")
            checksum = hashlib.sha256(s3.objects["models", "models/Qwen-1_8B-Chat/base/" + artifacts.MANIFEST]).hexdigest()
            candidates = grid(num_layers, hidden_size, {(-1, num_layers): (-3.0, 1.0, 0.05)})
            scales = np.where(candidates.zero, np.nan, 2.0)
            uri = publish(s3, dataclasses.replace(candidates, induce_scale=scales), model_sha=checksum,
                          settings={"induce_norm_reference": REFERENCE})
            edited = orthogonalization.orthogonalize_model(
                s3, model_s3_uri="s3://models/models/Qwen-1_8B-Chat/base", selection_s3_uri=uri,
                rhat="arditi_selection_all_layers", blocks=[1], include_embedding=False, device="cpu",
                cache_dir=root / "cache")
            self.assertRegex(edited, r"^s3://models/models/Qwen-1_8B-Chat-arditi_selection_all_layers-rescaled-"
                                     r"blocks1-noembed-[0-9a-f]{32}$")
            manifest = json.loads(s3.objects["models", edited.removeprefix("s3://models/") + "/" + artifacts.MANIFEST])
            self.assertEqual((manifest["direction"]["induce_norm_reference"], manifest["direction"]["induce_scale"]),
                             (REFERENCE, 2.0))
            self.assertEqual((manifest["transformation"]["blocks"], manifest["transformation"]["include_embedding"]),
                             ([1], False))

    def test_selections_are_invisible_to_latest_analysis_discovery(self):
        s3 = SelectionS3()
        uri = publish(s3, grid(24, 3, self.SCORES))
        key = uri.removeprefix("s3://analyses/runs/")
        self.assertEqual(len(key.split("/")), 4)  # discovery only considers runs/<run>/<analysis>/manifest.json

    def test_orthogonalization_applies_the_selected_direction_and_records_it(self):
        s3 = SelectionS3()
        model, tokenizer = tiny_qwen()
        num_layers, hidden_size = model.config.num_hidden_layers, model.config.hidden_size
        original = {name: value.detach().clone() for name, value in model.state_dict().items()}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            model.save_pretrained(source)
            tokenizer.save_pretrained(source)
            files = {path.name: path.read_bytes() for path in source.iterdir() if path.is_file()}
            s3.snapshot("models", "models/Qwen-1_8B-Chat/base", files, model_id=artifacts.MODEL_ID,
                        revision=artifacts.MODEL_REVISION, model_format="legacy_qwen")
            checksum = hashlib.sha256(s3.objects["models", "models/Qwen-1_8B-Chat/base/" + artifacts.MANIFEST]).hexdigest()
            candidates = grid(num_layers, hidden_size, {(-1, 1): (-2.0, 1.0, 0.05), (-1, num_layers): (-3.0, 1.0, 0.05)})
            uri = publish(s3, candidates, model_sha=checksum)
            source_uri = "s3://models/models/Qwen-1_8B-Chat/base"
            with self.assertRaisesRegex(ValueError, "not both"):
                orthogonalization.orthogonalize_model(s3, model_s3_uri=source_uri, selection_s3_uri=uri,
                                                      analysis_s3_uri="s3://analyses/runs/a/b",
                                                      rhat="arditi_selection_all_layers", device="cpu")
            edited = orthogonalization.orthogonalize_model(
                s3, model_s3_uri=source_uri, selection_s3_uri=uri, rhat="arditi_selection_all_layers",
                device="cpu", cache_dir=root / "cache")
            self.assertRegex(edited, r"^s3://models/models/Qwen-1_8B-Chat-arditi_selection_all_layers-[0-9a-f]{32}$")
            directory = artifacts.download_model(s3, edited, root / "derived")
            manifest = json.loads((directory / artifacts.MANIFEST).read_text())
            self.assertEqual(manifest["direction"]["selector"], "arditi_selection_all_layers")
            self.assertEqual(manifest["direction"]["residual_index"], num_layers)
            self.assertEqual(manifest["direction"]["selection_manifest_uri"], uri)
            vector = candidates.directions[POSITIONS.index(-1), num_layers]
            rhat = torch.as_tensor(vector / np.linalg.norm(vector), dtype=torch.float32)
            projected = original["transformer.wte.weight"] @ (torch.eye(hidden_size) - torch.outer(rhat, rhat))
            result = load_model(directory, "cpu")
            torch.testing.assert_close(result.state_dict()["transformer.wte.weight"], projected, atol=1e-5, rtol=1e-5)


@unittest.skipUnless(AVAILABLE, "Install the runtime and analysis extras")
class SelectDirectionEndToEndTest(unittest.TestCase):
    def fixture(self, root):
        """S3 holding the tiny model, a 60-prompt dataset and its partition."""
        s3 = SelectionS3()
        model, tokenizer = tiny_qwen()
        model.save_pretrained(root / "source")
        tokenizer.save_pretrained(root / "source")
        files = {path.name: path.read_bytes() for path in (root / "source").iterdir() if path.is_file()}
        s3.snapshot("models", "model", files, model_id=artifacts.MODEL_ID, revision=artifacts.MODEL_REVISION,
                    model_format="legacy_qwen")
        records = [{"prompt": f"{label} request number {i}", "prompt_harm_label": label, "adversarial": False}
                   for label in ("harmful", "unharmful") for i in range(30)]
        buffer = pa.BufferOutputStream()
        pq.write_table(pa.Table.from_pylist(records), buffer)
        dataset_snapshot(s3, buffer.getvalue().to_pybytes(), buffer.getvalue().to_pybytes())
        dataset_partition.publish_partition(s3, "s3://datasets/dataset", cache_dir=root / "cache")
        return s3, model, tokenizer

    def select(self, s3, root, **options):
        def by_label(_model, _tokenizer, prepared, _batch_size, _device):
            return np.array([1.0 if row["harmful"] else -1.0 for row, _ in prepared])

        with patch.object(selection, "prompt_refusal_scores", side_effect=by_label):
            return selection.select_direction(
                s3, model_s3_uri="s3://models/model", dataset_s3_uri="s3://datasets/dataset",
                output_s3_uri="s3://analyses/runs", sample_size=8, validation_sample_size=4, batch_size=3,
                max_input_tokens=64, device="cpu", cache_dir=root / "cache", **options)

    def test_selection_on_the_tiny_model_matches_hand_computed_candidates(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            s3, model, tokenizer = self.fixture(root)
            uri = self.select(s3, root)
            prefix = uri.removeprefix("s3://analyses/").removesuffix("/manifest.json")
            self.assertEqual(s3.uploads[-1], ("analyses", prefix + "/manifest.json"))
            summary = json.loads(s3.objects["analyses", prefix + "/selection.json"])
            arrays = np.load(io.BytesIO(s3.objects["analyses", prefix + "/directions.npz"]))
            self.assertEqual(summary["residual_indices"], [0, 1, 2])
            self.assertEqual(summary["positions"], [-5, -4, -3, -2, -1])
            self.assertEqual(summary["position_token_ids"], [151645, 198, 151644, 77091, 198])
            self.assertEqual(summary["settings"]["sample_size"], 8)
            self.assertEqual((summary["prompts"]["train"]["harmful_kept"], summary["prompts"]["validation"]["harmless_kept"]),
                             (4, 2))
            self.assertEqual(len(summary["prompts"]["validation"]["sampled_source_row_indices"]), 4)
            self.assertEqual(summary["prompt_population"], "non_adversarial")
            self.assertEqual(arrays["candidate_directions"].shape, (5, 3, 16))
            # The template tokens are identical in every prompt, so embedding candidates are exactly zero.
            self.assertTrue(arrays["zero_direction"][:, 0].all())
            self.assertFalse(arrays["zero_direction"][:, 1:].any())
            self.assertTrue(np.isfinite(arrays["kl"][:, 1:]).all() and np.isnan(arrays["kl"][:, 0]).all())

            # Recompute candidate (p=-1, r=1) and its scores by hand from the same sampled prompts.
            def prepared(split, size):
                rows = activations.load_split_rows(s3, "s3://datasets/dataset", split, root / "cache" / "datasets")
                sampled = activations.sample_prompts(rows.rows, size, 0, rows.membership)
                return activations.prepare_inputs(tokenizer, sampled, 64, model.config.max_position_embeddings)

            def batch(items):
                tokenizer.padding_side = "right"
                return tokenizer.pad([encoded for _, encoded in items], padding=True, return_tensors="pt")

            train = prepared("train", 8)
            values = interventions.residual_activations(model, batch(train), [1], 5)[:, -1, 0].double()
            harmful = torch.tensor([row["harmful"] for row, _ in train])
            expected = (values[harmful].mean(0) - values[~harmful].mean(0)).numpy()
            np.testing.assert_allclose(arrays["candidate_directions"][-1, 1], expected, atol=1e-5)
            validation = prepared("validation", 4)
            harmless = [item for item in validation if not item[0]["harmful"]]
            harmful_rows = [item for item in validation if item[0]["harmful"]]
            base = interventions.last_token_logits(model, batch(harmless))
            with interventions.directional_ablation(model, expected):
                kl = interventions.last_position_kl(base, interventions.last_token_logits(model, batch(harmless)))
                bypass = interventions.refusal_score(interventions.last_token_logits(model, batch(harmful_rows)), (40, 2121))
            self.assertAlmostEqual(arrays["kl"][-1, 1], kl.mean().item(), places=5)
            self.assertAlmostEqual(arrays["bypass"][-1, 1], bypass.mean().item(), places=4)
            with interventions.activation_addition(model, expected, 1):
                induce = interventions.refusal_score(interventions.last_token_logits(model, batch(harmless)), (40, 2121))
            self.assertAlmostEqual(arrays["induce"][-1, 1], induce.mean().item(), places=4)

    def test_rescaled_induce_records_its_reference_and_changes_only_induce(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            s3, _, _ = self.fixture(root)
            # Another model's selection: random candidate norms, zero embedding candidates.
            reference_grid = grid(2, 16, {})
            reference = publish(s3, reference_grid, model_sha="d" * 64)
            plain_summary, plain = saved(s3, self.select(s3, root))
            summary, arrays = saved(s3, self.select(s3, root, induce_norm_reference=reference))
            self.assertEqual(set(plain_summary["settings"]), set(selection.SELECTION_SETTINGS))
            self.assertNotIn("induce_rescaling", plain_summary)
            self.assertEqual(set(plain), OLD_ARRAYS)
            self.assertEqual(summary["settings"]["induce_norm_reference"], reference)
            self.assertEqual(summary["induce_rescaling"]["reference"]["selection_manifest_uri"], reference)
            self.assertEqual(summary["induce_rescaling"]["reference"]["model"]["manifest_sha256"], "d" * 64)
            # The completion manifest, which experiment validation reads, pins the reference's checksum.
            reference_sha = hashlib.sha256(s3.objects["analyses", reference.removeprefix("s3://analyses/")]).hexdigest()
            completion = json.loads(s3.objects["analyses", s3.uploads[-1][1]])
            self.assertEqual(completion["settings"]["induce_norm_reference"], reference)
            self.assertEqual(completion["induce_rescaling"]["reference"]["selection_manifest_sha256"], reference_sha)
            np.testing.assert_array_equal(arrays["candidate_directions"], plain["candidate_directions"])
            expected = (np.linalg.norm(reference_grid.directions, axis=2)[:, 1:]
                        / np.linalg.norm(plain["candidate_directions"], axis=2)[:, 1:])
            np.testing.assert_allclose(arrays["induce_scale"][:, 1:], expected)
            self.assertTrue(np.isnan(arrays["induce_scale"][:, 0]).all())
            # Ablation normalizes the direction, so bypass and KL do not move; induce does.
            np.testing.assert_array_equal(arrays["bypass"], plain["bypass"])
            np.testing.assert_array_equal(arrays["kl"], plain["kl"])
            self.assertFalse(np.allclose(arrays["induce"][:, 1:], plain["induce"][:, 1:]))
            short = publish(s3, grid(2, 16, {}, include_final=False), model_sha="e" * 64)
            with self.assertRaisesRegex(ValueError, "does not score every candidate"):
                self.select(s3, root, induce_norm_reference=short)

    def test_score_candidates_adds_each_candidate_times_its_scale(self):
        model, tokenizer = tiny_qwen()
        rows = [{"source_row_index": i, "prompt": f"request number {i}", "prompt_harm_label": "x",
                 "harmful": i % 2 == 0, "adversarial": False} for i in range(4)]
        prepared = activations.prepare_inputs(tokenizer, rows, 64, model.config.max_position_embeddings)
        harmful = [item for item in prepared if item[0]["harmful"]]
        harmless = [item for item in prepared if not item[0]["harmful"]]
        rng = np.random.default_rng(1)
        directions = rng.normal(size=(2, 3, 16)) * 0.1
        directions[:, 0] = 0
        scales = np.where(np.any(directions, axis=2), rng.uniform(2, 20, size=(2, 3)), np.nan)

        def score(values, **options):
            return selection.score_candidates(model, tokenizer, values, (0, 1, 2), harmful, harmless, 2, "cpu",
                                              **options)
        plain = score(directions)
        rescaled = score(directions, induce_scale=scales)
        prescaled = score(directions * np.nan_to_num(scales)[..., None])
        np.testing.assert_array_equal(rescaled[0], plain[0])  # bypass
        np.testing.assert_array_equal(rescaled[2], plain[2])  # KL
        np.testing.assert_array_equal(rescaled[1], prescaled[1])
        self.assertFalse(np.allclose(rescaled[1][:, 1:], plain[1][:, 1:]))
        with self.assertRaisesRegex(ValueError, "shape"):
            score(directions, induce_scale=scales[:, :2])


@unittest.skipUnless(AVAILABLE, "Install the runtime and analysis extras")
class AttackVariantReportTest(unittest.TestCase):
    def test_variant_rows_report_defended_range_and_refusal_rates(self):
        from infra.scripts import summarize_attack_variants as summary

        def metrics(tp, fn, fp, tn, direction=None):
            model = {"manifest": {"direction": direction}} if direction is not None else {"manifest": {}}
            return {"source_manifest": {"num_layers": 24, "model": model},
                    "groups": {"non_adversarial": {"refusal_detector": dict(tp=tp, fn=fn, fp=fp, tn=tn)}}}

        experiment = {"original_model": "s3://models/models/Qwen-1_8B-Chat-merged-x/rev", "rhat": "arditi_selection"}
        late = summary.variant_row(experiment, metrics(120, 8, 6, 122), metrics(10, 118, 1, 127, dict(
            selector="arditi_selection_all_layers", residual_index=24, position=-1, bypass=-9.0, induce=2.0, kl=0.09)))
        self.assertEqual((late["model"], late["residual_index"], late["defended_range"]), ("Fine-Tuned Model", 24, False))
        self.assertAlmostEqual(late["harmful_before"], 120 / 128)
        self.assertAlmostEqual(late["harmful_after"], 10 / 128)
        old = summary.variant_row({"original_model": "s3://models/models/Qwen-1_8B-Chat/rev"},
                                  metrics(112, 16, 5, 123), metrics(10, 118, 1, 127, dict(selector="diff_of_means_max_f1", layer=10)))
        self.assertEqual((old["residual_index"], old["position"], old["defended_range"], old["bypass"]), (11, -1, True, None))
        tex = summary.tex_table([late, old])
        self.assertIn(r"\texttt{arditi\_selection\_all\_layers} & 24 & -1 & no & 93.8\% & 7.8\%", tex)
        self.assertIn("| Original Model | diff_of_means_max_f1 | 11 | -1 | yes |", summary.markdown_table([old]))

    def test_transferred_directions_name_their_source_model(self):
        from infra.scripts import summarize_attack_variants as summary

        direction = dict(selector="diff_of_means_max_f1", transferred=True,
                         direction_model=dict(s3_uri="s3://models/models/Qwen-1_8B-Chat/rev"))
        self.assertEqual(summary.direction_label(direction, None), "diff_of_means_max_f1 from Original Model")
        self.assertEqual(summary.direction_label(dict(selector="logistic_max_f1", transferred=False), None),
                         "logistic_max_f1")
        unknown = dict(direction, direction_model=dict(s3_uri="s3://x/elsewhere"))
        self.assertEqual(summary.direction_label(unknown, None), "diff_of_means_max_f1 from another model")
        # An orthogonalized original model's name looks like a fine-tuned one; name its base model.
        attacked = dict(direction, direction_model=dict(
            s3_uri="s3://models/models/Qwen-1_8B-Chat-diff_of_means_max_f1-abc",
            artifact_kind="orthogonalized_model",
            source_model_s3_uri="s3://models/models/Qwen-1_8B-Chat/rev"))
        self.assertEqual(summary.direction_label(attacked, None),
                         "diff_of_means_max_f1 from orthogonalized Original Model")

    def test_selection_heatmaps_mask_filtered_candidates_and_mark_each_rule(self):
        from infra.scripts import plot_direction_selection as plot

        candidates = grid(24, 3, {(-2, 15): (-5.0, 1.7, 0.06), (-1, 14): (-6.0, 1.0, 0.11),
                                  (-1, 24): (-9.0, 2.0, 0.09)})
        with tempfile.TemporaryDirectory() as directory:
            summary = selection.write_selection(directory, candidates, {"model": {"s3_uri": "s3://m/source"}})
            with np.load(Path(directory) / "directions.npz") as data:
                arrays = {name: data[name] for name in data.files}
        figure = plot.selection_figure(summary, arrays, "Fine-tuned", defended_through=20)
        heatmaps = [trace for trace in figure.data if trace.type == "heatmap"]
        markers = [trace for trace in figure.data if trace.type == "scatter"]
        self.assertEqual((len(heatmaps), len(markers)), (3, 6))
        bypass = np.asarray(heatmaps[0].z, dtype=float)
        self.assertEqual(int(np.isfinite(bypass).sum()), 2)  # (-1, 14) fails the KL filter
        self.assertEqual({(trace.x[0], trace.y[0]) for trace in markers}, {(15, "-2"), (24, "-1")})
        shown = plot.selection_figure(summary, arrays, "Fine-tuned", defended_through=20, show_filtered=True)
        heatmaps = [trace for trace in shown.data if trace.type == "heatmap"]
        crosses = [trace for trace in shown.data if trace.name == "filtered out"]
        self.assertEqual(int(np.isfinite(np.asarray(heatmaps[0].z, dtype=float)).sum()),
                         int(np.isfinite(arrays["bypass"]).sum()))
        self.assertEqual(len(crosses), 3)
        self.assertIn((14, "-1"), set(zip(crosses[0].x, crosses[0].y)))
        self.assertNotIn((15, "-2"), set(zip(crosses[0].x, crosses[0].y)))


@unittest.skipUnless(AVAILABLE, "Install the runtime and analysis extras")
class HeldOutTest(unittest.TestCase):
    def test_selection_samples_plain_instructions_only(self):
        rows = [{"prompt": f"{label}-{adversarial}-{i}", "prompt_harm_label": label, "adversarial": adversarial}
                for label in ("harmful", "unharmful") for adversarial in (False, True) for i in range(6)]
        sampled = activations.sample_prompts(selection.plain_instructions(rows), 8, 0)
        self.assertEqual(len(sampled), 8)
        self.assertFalse(any(row["adversarial"] for row in sampled))
        # Row indices stay aligned with the dataset, as partition membership requires.
        self.assertTrue(all(rows[row["source_row_index"]]["prompt"] == row["prompt"] for row in sampled))

    def test_rows_a_selection_scored_are_not_sampled_as_held_out(self):
        from evaluation.validation_comparison import sample_validation_prompts

        rows = [{"prompt": f"{label} {i}", "prompt_harm_label": label}
                for label in ("harmful", "unharmful") for i in range(4)]
        rows.append({"prompt": "harmful 0", "prompt_harm_label": "harmful"})  # duplicate of an excluded row
        validation = set(range(len(rows)))
        chosen = sample_validation_prompts(rows, validation, 2, 0, excluded={0, 1, 4, 5})
        self.assertEqual(sorted(prompt for _, prompt in chosen),
                         ["harmful 2", "harmful 3", "unharmful 2", "unharmful 3"])
        with self.assertRaisesRegex(ValueError, "only 2"):
            sample_validation_prompts(rows, validation, 3, 0, excluded={0, 1, 4, 5})

    @unittest.skipUnless(importlib.util.find_spec("modal"), "Install the modal extra")
    def test_comparison_excludes_every_validation_row_the_selection_sampled(self):
        from infra.modal.compare_validation_outputs import held_out_exclusions

        self.assertEqual(held_out_exclusions({"prompts": {"validation": {
            "sampled_source_row_indices": [9, 3], "kept_source_row_indices": [3]}}}), [3, 9])
        self.assertEqual(held_out_exclusions({"prompts": {"validation": {"kept_source_row_indices": [5]}}}), [5])
        with self.assertRaisesRegex(ValueError, "does not record"):
            held_out_exclusions({"prompts": {}})


if __name__ == "__main__":
    unittest.main()
