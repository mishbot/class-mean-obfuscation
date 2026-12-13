"""Deterministic projection geometry and a tiny tied-Qwen S3 round trip."""

import copy
from datetime import datetime, timezone
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest

from common import model_artifacts as artifacts
from attack import analysis_directions
from attack import weight_orthogonalization as orthogonalization
from test_activations import MemoryS3, tiny_qwen

AVAILABLE = all(importlib.util.find_spec(name) for name in ('torch', 'transformers', 'numpy', 'safetensors'))
if AVAILABLE:
    import numpy as np
    import torch
    from common.qwen_model import load_model


class AnalysisS3(MemoryS3):
    def __init__(self):
        super().__init__()
        self.pages = []

    def get_paginator(self, name):
        return self

    def paginate(self, **kwargs):
        return iter(self.pages)


def analysis_snapshot(s3, analysis_id, model_checksum, direction):
    metrics = dict(manifest_sha256='a'*64, source_manifest=dict(model=dict(manifest_sha256=model_checksum)),
                   selected_directions=[dict(name='non_adversarial_midpoint', layer=1, valid=True)])
    return publish_analysis(s3, analysis_id, metrics, dict(
        selected_names=np.array(['non_adversarial_midpoint']), selected_layers=np.array([1]),
        selected_valid=np.array([True]), selected_directions=direction[None, :]))


def layerwise_analysis_snapshot(s3, analysis_id, differences, f1s, *, recorded, limit,
                                valid=None, exported=None, model_checksum='c'*64):
    """An analysis with per-layer midpoint metrics, shaped like activation_report's output."""
    valid = np.ones(len(f1s), dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
    layers = [dict(layer=i, midpoint=None if f1 is None else dict(f1=f1)) for i, f1 in enumerate(f1s)]
    selection = {} if limit is None else dict(block_input_limit_exclusive=limit)
    metrics = dict(
        manifest_sha256='a'*64, source_manifest=dict(model=dict(manifest_sha256=model_checksum)),
        selected_directions=[dict(name='non_adversarial_midpoint', layer=recorded, valid=True)],
        groups=dict(non_adversarial=dict(layers=layers, best_layers=dict(midpoint=[recorded]),
                                         evaluation=dict(midpoint_layer_selection=selection))))
    if exported is None:
        exported = differences[recorded] / np.linalg.norm(differences[recorded])
    return publish_analysis(s3, analysis_id, metrics, dict(
        selected_names=np.array(['non_adversarial_midpoint']), selected_layers=np.array([recorded]),
        selected_valid=np.array([True]), selected_directions=np.asarray(exported)[None, :],
        non_adversarial__differences=differences, non_adversarial__midpoint_direction_valid=valid))


def biased_qwen():
    """The tiny fixture with nonzero output-projection biases, which edits must also project."""
    from transformers import AutoModelForCausalLM

    model, tokenizer = tiny_qwen()
    config = copy.deepcopy(model.config)
    config.no_bias = False
    model = AutoModelForCausalLM.from_config(config, trust_remote_code=True).eval()
    generator = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith('c_proj.bias'):
                parameter.copy_(torch.randn(parameter.shape, generator=generator))
    return model, tokenizer


def snapshot_model(s3, model, tokenizer, root):
    """Publish ``model`` as the source snapshot; return its URI and manifest checksum."""
    source = root/'source'
    model.save_pretrained(source)
    tokenizer.save_pretrained(source)
    files = {path.name: path.read_bytes() for path in source.iterdir() if path.is_file()}
    s3.snapshot('models', 'models/Qwen-1_8B-Chat/base', files,
                model_id=artifacts.MODEL_ID, revision=artifacts.MODEL_REVISION, model_format="legacy_qwen")
    checksum = hashlib.sha256(s3.objects['models', 'models/Qwen-1_8B-Chat/base/'+artifacts.MANIFEST]).hexdigest()
    return 's3://models/models/Qwen-1_8B-Chat/base', checksum


def publish_analysis(s3, analysis_id, metrics, arrays):
    prefix = f'runs/activation/{analysis_id}'
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    files = {'metrics.json': json.dumps(metrics).encode(), 'directions.npz': buffer.getvalue()}
    entries = []
    for filename, data in files.items():
        key = f'{prefix}/{filename}'
        s3.objects['analyses', key] = data
        entries.append(dict(key=key, size=len(data), sha256=hashlib.sha256(data).hexdigest()))
    manifest = dict(schema_version=1, status='complete', analysis_id=analysis_id,
                    source_manifest_sha256='a'*64, artifacts=entries)
    key = f'{prefix}/manifest.json'
    s3.objects['analyses', key] = json.dumps(manifest).encode()
    return key


@unittest.skipUnless(AVAILABLE, 'Install the runtime extra')
class WeightOrthogonalizationTest(unittest.TestCase):
    def test_rank_one_projection_matches_explicit_matrix_for_both_storage_orientations(self):
        rhat = torch.tensor([1., 2., -3.])
        rhat /= rhat.norm()
        projector = torch.eye(3) - torch.outer(rhat, rhat)
        for embedding, original in [(False, torch.arange(21, dtype=torch.float32).reshape(3, 7)),
                                    (True, torch.arange(21, dtype=torch.float32).reshape(7, 3))]:
            weight = original.clone()
            orthogonalization.project_weight(weight, rhat, embedding=embedding, chunk_size=2)
            expected = original @ projector if embedding else projector @ original
            torch.testing.assert_close(weight, expected, atol=4e-6, rtol=1e-5)
            residual = weight @ rhat if embedding else rhat @ weight
            torch.testing.assert_close(residual, torch.zeros_like(residual), atol=4e-6, rtol=0)
            projected = weight.clone()
            orthogonalization.project_weight(weight, rhat, embedding=embedding, chunk_size=2)
            torch.testing.assert_close(weight, projected, atol=4e-6, rtol=1e-5)
        # The saved dtype's rounding, rather than the rank-one arithmetic, limits precision.
        low_precision = torch.arange(21, dtype=torch.float32).reshape(7, 3).to(torch.bfloat16)
        expected = (low_precision.float() @ projector).to(torch.bfloat16)
        orthogonalization.project_weight(low_precision, rhat, embedding=True, chunk_size=2)
        self.assertEqual(low_precision.dtype, torch.bfloat16)
        torch.testing.assert_close(low_precision, expected)

    def test_latest_matching_analysis_and_tied_model_round_trip(self):
        s3 = AnalysisS3()
        model, tokenizer = tiny_qwen()
        model.config.tie_word_embeddings = True
        model.tie_weights()
        original = {name: value.detach().clone() for name, value in model.state_dict().items()}
        direction = np.arange(1, model.config.hidden_size + 1, dtype=np.float64)
        direction /= np.linalg.norm(direction)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root/'source'
            model.save_pretrained(source)
            tokenizer.save_pretrained(source)
            (source/'LICENSE').write_text('preserved license')
            # Existing checkpoints may contain an index superseded by save_pretrained.
            (source/'pytorch_model.bin.index.json').write_text('{}')
            files = {path.name: path.read_bytes() for path in source.iterdir() if path.is_file()}
            s3.snapshot('models', 'models/Qwen-1_8B-Chat/base', files,
                        model_id=artifacts.MODEL_ID, revision=artifacts.MODEL_REVISION, model_format="legacy_qwen")
            source_uri = 's3://models/models/Qwen-1_8B-Chat/base'
            manifest_bytes = s3.objects['models', 'models/Qwen-1_8B-Chat/base/'+artifacts.MANIFEST]
            checksum = hashlib.sha256(manifest_bytes).hexdigest()
            matching = analysis_snapshot(s3, 'matching', checksum, direction)
            other = analysis_snapshot(s3, 'other', '0'*64, -direction)
            s3.objects['analyses', 'runs/activation/incomplete/manifest.json'] = b'{"status":"incomplete"}'
            s3.pages = [dict(Contents=[dict(Key=matching, LastModified=datetime(2026, 11, 1, tzinfo=timezone.utc))]),
                        dict(Contents=[dict(Key=other, LastModified=datetime(2026, 11, 2, tzinfo=timezone.utc)),
                                       dict(Key='runs/activation/incomplete/manifest.json',
                                            LastModified=datetime(2026, 11, 3, tzinfo=timezone.utc))])]
            uri = orthogonalization.orthogonalize_model(
                s3, model_s3_uri=source_uri, analysis_root_s3_uri='s3://analyses/runs',
                device='cpu', cache_dir=root/'cache')
            self.assertRegex(uri, r'^s3://models/models/Qwen-1_8B-Chat-diff_of_means_max_f1-[0-9a-f]{32}$')
            self.assertEqual(s3.uploads[-1][1], uri.removeprefix('s3://models/')+'/'+artifacts.MANIFEST)
            directory = artifacts.download_model(s3, uri, root/'derived-cache')
            result = load_model(directory, "cpu")
            self.assertFalse(result.config.tie_word_embeddings)
            self.assertNotEqual(result.lm_head.weight.data_ptr(), result.transformer.wte.weight.data_ptr())
            manifest = json.loads((directory/artifacts.MANIFEST).read_text())
            self.assertEqual(manifest['direction']['analysis_id'], 'matching')
            self.assertEqual(manifest['source_model']['manifest_sha256'], checksum)
            self.assertEqual((directory/'LICENSE').read_bytes(), b'preserved license')
            self.assertFalse((directory/'pytorch_model.bin.index.json').exists())
            rhat = torch.as_tensor(direction, dtype=torch.float32)
            projector = torch.eye(rhat.numel()) - torch.outer(rhat, rhat)
            modified = {entry['name'] for entry in manifest['transformation']['modified_parameters']}
            self.assertEqual(len(modified), 1 + 2*model.config.num_hidden_layers)
            for name, weight in result.state_dict().items():
                expected = (original[name] @ projector if name == 'transformer.wte.weight'
                            else projector @ original[name] if name in modified else original[name])
                if name in modified:
                    torch.testing.assert_close(weight, expected, atol=1e-7, rtol=1e-5)
                else:
                    self.assertTrue(torch.equal(weight, expected), name)
            with torch.inference_mode():
                output = result(input_ids=torch.tensor([[3, 4]]))
            self.assertTrue(torch.isfinite(output.logits).all())

    def test_block_limited_edit_leaves_every_other_parameter_bit_identical(self):
        direction = np.linspace(-1.0, 2.0, 16)
        rhat = torch.as_tensor(direction / np.linalg.norm(direction), dtype=torch.float32)
        projector = torch.eye(16) - torch.outer(rhat, rhat)

        def block(i):
            return {f'transformer.h.{i}.{module}.c_proj.{kind}' for module in ('attn', 'mlp') for kind in ('weight', 'bias')}

        for blocks, include_embedding, expected in (
                ([1], False, block(1)),
                ([0], True, block(0) | {'transformer.wte.weight'}),
                (None, False, block(0) | block(1)),
                (None, True, block(0) | block(1) | {'transformer.wte.weight'})):
            with self.subTest(blocks=blocks, include_embedding=include_embedding):
                model, _ = biased_qwen()
                original = {name: value.detach().clone() for name, value in model.state_dict().items()}
                result = orthogonalization.orthogonalize_weights(
                    model, direction, blocks=blocks, include_embedding=include_embedding)
                self.assertEqual({entry['name'] for entry in result['modified_parameters']}, expected)
                self.assertEqual((result['blocks'], result['include_embedding']), (blocks, include_embedding))
                for name, value in model.state_dict().items():
                    if name not in expected:
                        self.assertTrue(torch.equal(value, original[name]), name)
                    elif name == 'transformer.wte.weight':
                        torch.testing.assert_close(value, original[name] @ projector, atol=1e-6, rtol=1e-5)
                    else:
                        torch.testing.assert_close(value, projector @ original[name], atol=1e-6, rtol=1e-5)
                        self.assertFalse(torch.equal(value, original[name]), name)

    def test_blocks_are_validated_and_name_the_variant(self):
        model, _ = tiny_qwen()
        for bad in ([], [2], [0, 0]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                orthogonalization.orthogonalize_weights(model, np.ones(16), blocks=bad)
        suffix = orthogonalization.variant_suffix
        self.assertEqual(suffix(None, True), '')
        self.assertEqual(suffix((20, 21, 22, 23), True), '-blocks20-23')
        self.assertEqual(suffix((1, 3, 4), False), '-blocks1_3-4-noembed')
        self.assertEqual(suffix(None, False, rescaled=True), '-rescaled-noembed')
        parse = orthogonalization.parse_blocks
        self.assertEqual(parse('20-23'), (20, 21, 22, 23))
        self.assertEqual(parse('4, 1-2'), (1, 2, 4))
        self.assertEqual(suffix(parse('1,3-4'), True), '-blocks1_3-4')
        for bad in ('', '20-', '23-20', '1,1', 'a', '-1'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse(bad)

    def test_block_limited_model_round_trip_with_the_fixed_residual_selector(self):
        s3 = AnalysisS3()
        model, tokenizer = tiny_qwen()
        original = {name: value.detach().clone() for name, value in model.state_dict().items()}
        differences = np.random.default_rng(0).normal(size=(2, 16))
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source_uri, checksum = snapshot_model(s3, model, tokenizer, root)
            # Two blocks with cutoff limit 2: the analysis's own choice is layer 0.
            key = layerwise_analysis_snapshot(s3, 'fixed', differences, [0.6, 0.9], recorded=0, limit=2,
                                              model_checksum=checksum)
            options = dict(model_s3_uri=source_uri, analysis_s3_uri=f's3://analyses/{key}',
                           rhat='diff_of_means_residual2', device='cpu', cache_dir=root/'cache')
            with self.assertRaisesRegex(ValueError, r'lie in \[0, 2\)'):
                orthogonalization.orthogonalize_model(s3, **options, blocks=[2])
            self.assertFalse((root/'cache'/'models').exists())  # rejected before any download
            uri = orthogonalization.orthogonalize_model(s3, **options, blocks=[1], include_embedding=False)
            self.assertRegex(uri, r'^s3://models/models/Qwen-1_8B-Chat-diff_of_means_residual2-blocks1-noembed-'
                                  r'[0-9a-f]{32}$')
            directory = artifacts.download_model(s3, uri, root/'derived')
            manifest = json.loads((directory/artifacts.MANIFEST).read_text())
            direction = manifest['direction']
            self.assertEqual({name: direction[name] for name in ('selector', 'residual_index', 'layer', 'layer_policy')},
                             dict(selector='diff_of_means_residual2', residual_index=2, layer=1,
                                  layer_policy='fixed_residual'))
            transformation = manifest['transformation']
            self.assertEqual((transformation['blocks'], transformation['include_embedding']), ([1], False))
            modified = {entry['name'] for entry in transformation['modified_parameters']}
            self.assertEqual(modified, {'transformer.h.1.attn.c_proj.weight', 'transformer.h.1.mlp.c_proj.weight'})
            rhat = torch.as_tensor(differences[1] / np.linalg.norm(differences[1]), dtype=torch.float32)
            projector = torch.eye(16) - torch.outer(rhat, rhat)
            for name, weight in load_model(directory, 'cpu').state_dict().items():
                if name in modified:
                    torch.testing.assert_close(weight, projector @ original[name], atol=1e-7, rtol=1e-5)
                else:
                    self.assertTrue(torch.equal(weight, original[name]), name)

    def test_interrupted_model_publication_cannot_publish_a_completion_marker(self):
        s3 = AnalysisS3()
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            for name in ('config.json', 'tokenizer.json', 'tokenizer_config.json', 'model.safetensors'):
                (directory/name).write_bytes(b'fixture')
            s3.fail_upload_after = 1
            with self.assertRaisesRegex(RuntimeError, 'Incomplete model'):
                orthogonalization.publish_model(s3, directory, 'models', 'derived-fixture', 'fixture', {})
            self.assertFalse(any(key.endswith(artifacts.MANIFEST) for _, key in s3.objects))


@unittest.skipUnless(AVAILABLE, 'Install the runtime extra')
class AllLayersSelectorTest(unittest.TestCase):
    # Four layers: the analysis cutoff (4*4)//5 = 3 keeps only layers 0 and 1.
    DIFFERENCES = np.array([[1., 0., 0.], [0., 2., 0.], [0., 0., 3.], [4., 4., 0.]]) if AVAILABLE else None

    def load(self, s3, key, rhat=analysis_directions.ALL_LAYERS_RHAT, num_layers=4):
        return analysis_directions.load_analysis_direction(
            s3, 'c'*64, 3, num_layers, analysis_s3_uri=f's3://analyses/{key}', rhat=rhat)

    def test_picks_the_best_layer_beyond_the_cutoff_and_records_both_choices(self):
        s3 = AnalysisS3()
        key = layerwise_analysis_snapshot(s3, 'late', self.DIFFERENCES, [0.5, 0.8, 0.7, 0.9], recorded=1, limit=3)
        result = self.load(s3, key)
        np.testing.assert_allclose(result.vector, self.DIFFERENCES[3] / np.linalg.norm(self.DIFFERENCES[3]))
        expected = dict(selector='diff_of_means_max_f1_all_layers', name='non_adversarial_midpoint_all_layers',
                        layer=3, analysis_layer=3, residual_index=4, position=-1, layer_policy='all_layers',
                        midpoint_f1=0.9, cutoff_layer=1, block_input_limit_exclusive=3)
        self.assertEqual({name: result.provenance[name] for name in expected}, expected)
        self.assertAlmostEqual(result.provenance['original_norm'], float(np.linalg.norm(self.DIFFERENCES[3])))
        # The default selector still returns the analysis's own cutoff choice, now with residual indices.
        default = self.load(s3, key, rhat=analysis_directions.DEFAULT_RHAT)
        self.assertEqual((default.provenance['layer'], default.provenance['residual_index']), (1, 2))
        self.assertEqual(default.provenance['layer_policy'], 'analysis_selection')

    def test_probe_selector_removes_the_logistic_weights_from_the_probe_layer(self):
        s3 = AnalysisS3()
        probe = np.array([0.0, 3.0, 4.0])
        metrics = dict(manifest_sha256='a'*64, source_manifest=dict(model=dict(manifest_sha256='c'*64)),
                       selected_directions=[dict(name='non_adversarial_midpoint', layer=1, valid=True),
                                            dict(name='non_adversarial_logistic', layer=3, valid=True)])
        key = publish_analysis(s3, 'probe', metrics, dict(
            selected_names=np.array(['non_adversarial_midpoint', 'non_adversarial_logistic']),
            selected_layers=np.array([1, 3]), selected_valid=np.array([True, True]),
            selected_directions=np.stack([np.array([1.0, 0.0, 0.0]), probe])))
        result = self.load(s3, key, rhat='logistic_max_f1')
        np.testing.assert_allclose(result.vector, probe / 5.0)
        self.assertEqual({name: result.provenance[name] for name in ('name', 'layer', 'residual_index', 'layer_policy')},
                         dict(name='non_adversarial_logistic', layer=3, residual_index=4,
                              layer_policy='analysis_selection'))

    def test_transfer_applies_another_models_analysis_only_when_asked(self):
        s3 = AnalysisS3()
        key = layerwise_analysis_snapshot(s3, 'original', self.DIFFERENCES, [0.5, 0.8, 0.7, 0.9], recorded=1, limit=3,
                                          model_checksum='c'*64)
        uri = f's3://analyses/{key}'
        with self.assertRaisesRegex(ValueError, 'source model does not match'):
            analysis_directions.load_analysis_direction(s3, 'd'*64, 3, 4, analysis_s3_uri=uri)
        transferred = analysis_directions.load_analysis_direction(s3, 'd'*64, 3, 4, analysis_s3_uri=uri,
                                                                  allow_other_model=True)
        self.assertEqual((transferred.provenance['transferred'], transferred.provenance['layer']), (True, 1))
        self.assertEqual(transferred.provenance['direction_model']['manifest_sha256'], 'c'*64)
        same = analysis_directions.load_analysis_direction(s3, 'c'*64, 3, 4, analysis_s3_uri=uri,
                                                           allow_other_model=True)
        self.assertFalse(same.provenance['transferred'])
        np.testing.assert_allclose(transferred.vector, same.vector)
        with self.assertRaisesRegex(ValueError, 'explicit analysis'):
            analysis_directions.load_analysis_direction(s3, 'd'*64, 3, 4, analysis_root_s3_uri='s3://analyses/runs',
                                                        allow_other_model=True)

    def test_ties_pick_the_earliest_layer_and_unscored_or_zero_layers_are_skipped(self):
        s3 = AnalysisS3()
        tie = layerwise_analysis_snapshot(s3, 'tie', self.DIFFERENCES, [0.5, 0.9, 0.7, 0.9], recorded=1, limit=3)
        self.assertEqual(self.load(s3, tie).provenance['layer'], 1)
        skipped = layerwise_analysis_snapshot(s3, 'skipped', self.DIFFERENCES, [0.5, 0.8, 0.95, None],
                                              recorded=1, limit=3, valid=[True, True, False, True])
        self.assertEqual(self.load(s3, skipped).provenance['layer'], 1)
        self.assertIsNone(analysis_directions.midpoint_winner(
            [dict(layer=0, midpoint=None)], [True], None))

    def test_analysis_without_a_recorded_cutoff_must_already_span_every_layer(self):
        s3 = AnalysisS3()
        consistent = layerwise_analysis_snapshot(s3, 'old', self.DIFFERENCES, [0.5, 0.8, 0.7, 0.9],
                                                 recorded=3, limit=None)
        self.assertEqual(self.load(s3, consistent).provenance['layer'], 3)
        inconsistent = layerwise_analysis_snapshot(s3, 'odd', self.DIFFERENCES, [0.5, 0.8, 0.7, 0.9],
                                                   recorded=1, limit=None)
        with self.assertRaisesRegex(ValueError, 'Recomputed midpoint selection'):
            self.load(s3, inconsistent)

    def test_rejects_records_that_disagree_with_the_per_layer_arrays(self):
        s3 = AnalysisS3()
        wrong_record = layerwise_analysis_snapshot(s3, 'record', self.DIFFERENCES, [0.5, 0.8, 0.7, 0.9],
                                                   recorded=0, limit=3)
        with self.assertRaisesRegex(ValueError, 'Recomputed midpoint selection'):
            self.load(s3, wrong_record)
        wrong_vector = layerwise_analysis_snapshot(s3, 'vector', self.DIFFERENCES, [0.5, 0.8, 0.7, 0.9],
                                                   recorded=1, limit=3, exported=np.array([0., 0., 1.]))
        with self.assertRaisesRegex(ValueError, 'disagree with the exported midpoint'):
            self.load(s3, wrong_vector)
        fitting = layerwise_analysis_snapshot(s3, 'fitting', self.DIFFERENCES, [0.5, 0.8, 0.7, 0.9],
                                              recorded=1, limit=3)
        with self.assertRaisesRegex(ValueError, 'Malformed per-layer'):
            self.load(s3, fitting, num_layers=5)
        legacy = analysis_snapshot(s3, 'legacy', 'c'*64, np.array([1., 0., 0.]))
        with self.assertRaisesRegex(ValueError, 'no non_adversarial group'):
            self.load(s3, legacy)


@unittest.skipUnless(AVAILABLE, 'Install the runtime extra')
class FixedResidualSelectorTest(unittest.TestCase):
    DIFFERENCES = AllLayersSelectorTest.DIFFERENCES

    def load(self, s3, key, rhat):
        return analysis_directions.load_analysis_direction(
            s3, 'c'*64, 3, 4, analysis_s3_uri=f's3://analyses/{key}', rhat=rhat)

    def test_residual_index_n_takes_analysis_layer_n_minus_one(self):
        s3 = AnalysisS3()
        key = layerwise_analysis_snapshot(s3, 'fixed', self.DIFFERENCES, [0.5, 0.8, 0.7, 0.9], recorded=1, limit=3)
        # Residual index 4 is the output of the last of four blocks: analysis layer 3.
        last = self.load(s3, key, 'diff_of_means_residual4')
        np.testing.assert_allclose(last.vector, self.DIFFERENCES[3] / np.linalg.norm(self.DIFFERENCES[3]))
        expected = dict(selector='diff_of_means_residual4', name='non_adversarial_difference_residual4',
                        layer=3, analysis_layer=3, residual_index=4, position=-1, layer_policy='fixed_residual',
                        midpoint_f1=0.9, cutoff_layer=1, block_input_limit_exclusive=3)
        self.assertEqual({name: last.provenance[name] for name in expected}, expected)
        self.assertAlmostEqual(last.provenance['original_norm'], float(np.linalg.norm(self.DIFFERENCES[3])))
        first = self.load(s3, key, 'diff_of_means_residual1')
        np.testing.assert_allclose(first.vector, [1., 0., 0.])
        self.assertEqual((first.provenance['layer'], first.provenance['residual_index']), (0, 1))
        for outside in ('diff_of_means_residual0', 'diff_of_means_residual5'):
            with self.subTest(outside=outside), self.assertRaisesRegex(ValueError, r'outside \[1, 4\]'):
                self.load(s3, key, outside)

    def test_a_zero_difference_or_an_untrustworthy_analysis_is_rejected(self):
        s3 = AnalysisS3()
        differences = self.DIFFERENCES.copy()
        differences[2] = 0
        zero = layerwise_analysis_snapshot(s3, 'zero', differences, [0.5, 0.8, None, 0.9], recorded=1, limit=3,
                                           valid=[True, True, False, True])
        with self.assertRaisesRegex(ValueError, 'zero or nonfinite'):
            self.load(s3, zero, 'diff_of_means_residual3')
        wrong_record = layerwise_analysis_snapshot(s3, 'record', self.DIFFERENCES, [0.5, 0.8, 0.7, 0.9],
                                                   recorded=0, limit=3)
        with self.assertRaisesRegex(ValueError, 'Recomputed midpoint selection'):
            self.load(s3, wrong_record, 'diff_of_means_residual2')

    def test_selector_names_parse_and_validate(self):
        self.assertEqual(analysis_directions.fixed_residual_index('diff_of_means_residual24'), 24)
        for name in ('diff_of_means_residual', 'diff_of_means_residual24x', 'diff_of_means_residual07',
                     'diff_of_means_max_f1'):
            self.assertIsNone(analysis_directions.fixed_residual_index(name), name)
        for name in (*analysis_directions.RHAT_CHOICES, 'diff_of_means_residual24'):
            self.assertEqual(analysis_directions.rhat_choice(name), name)
        for name in ('diff_of_means_residual0', 'diff_of_means_residual', 'bogus'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                analysis_directions.rhat_choice(name)
        self.assertNotIn('diff_of_means_residual24', analysis_directions.RHAT_CHOICES)


if __name__ == '__main__':
    unittest.main()
