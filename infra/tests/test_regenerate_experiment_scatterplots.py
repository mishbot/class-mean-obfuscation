"""Offline checks for local PNG regeneration from exported analysis arrays."""

import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from test_activation_analysis import AVAILABLE

if AVAILABLE:
    import numpy as np
    import plotly.graph_objects as go

    from attack.activation_report import render_scatterplot_pngs

from attack.activation_report import download_analysis_plot_artifacts
from infra.scripts.regenerate_experiment_scatterplots import analysis_stages


class ArtifactS3:
    def __init__(self, objects):
        self.objects = objects

    def get_object(self, Bucket, Key):
        return {"Body": io.BytesIO(self.objects[Key])}


class DownloadAnalysisArtifactsTest(unittest.TestCase):
    def test_downloads_only_verified_numerical_artifacts(self):
        metrics = json.dumps({"manifest_sha256": "a" * 64}).encode()
        directions = b"npz fixture"
        prefix = "runs/run-id/analysis-id"
        entries = [
            {
                "key": f"{prefix}/{name}",
                "size": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
            for name, data in (("metrics.json", metrics), ("directions.npz", directions))
        ]
        manifest = json.dumps(
            {
                "schema_version": 1,
                "status": "complete",
                "analysis_id": "analysis-id",
                "source_manifest_sha256": "a" * 64,
                "artifacts": entries,
            }
        ).encode()
        s3 = ArtifactS3(
            {
                f"{prefix}/manifest.json": manifest,
                f"{prefix}/metrics.json": metrics,
                f"{prefix}/directions.npz": directions,
            }
        )
        loaded_metrics, loaded_directions = download_analysis_plot_artifacts(
            s3, f"s3://analysis-bucket/{prefix}/report.html"
        )
        self.assertEqual(loaded_metrics["manifest_sha256"], "a" * 64)
        self.assertEqual(loaded_directions, directions)


class ExperimentStageSelectionTest(unittest.TestCase):
    def test_returns_both_analysis_stages(self):
        experiment = {
            "stages": {
                "original_analysis": {"status": "complete"},
                "orthogonalized_analysis": {"status": "complete"},
            },
            "original_analysis": "s3://analysis/original/report.html",
            "orthogonalized_analysis": "s3://analysis/orthogonalized/report.html",
        }
        self.assertEqual(
            analysis_stages(experiment),
            [
                ("original_analysis", "originalqwen"),
                ("orthogonalized_analysis", "originalqwen_orthogonalized"),
            ],
        )

    def test_requires_both_stages_to_be_complete(self):
        experiment = {
            "stages": {"original_analysis": {"status": "complete"}},
            "original_analysis": "s3://analysis/original/report.html",
        }
        with self.assertRaisesRegex(ValueError, "orthogonalized_analysis is not complete"):
            analysis_stages(experiment)

@unittest.skipUnless(AVAILABLE, "Install the analysis extra")
class ScatterplotRegenerationTest(unittest.TestCase):
    def test_renders_both_plot_variants_to_collision_safe_experiment_directory(self):
        arrays = io.BytesIO()
        np.savez_compressed(
            arrays,
            non_adversarial__harmful=np.array([True, False]),
            non_adversarial__refusal_metric=np.array([2.0, -1.0]),
            non_adversarial__coordinates=np.array([[[1.0, 0.0], [-1.0, 0.0]], [[2.0, 1.0], [-2.0, -1.0]]]),
        )
        metrics = {
            "groups": {
                "non_adversarial": {"best_layers": {"midpoint": [1, 0]}},
            }
        }
        written = []

        def fake_write_image(figure, file, **kwargs):
            Path(file).write_bytes(b"png")
            written.append((Path(file).name, figure.data[0].x.tolist()))

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "experiment-a1b2"
            with patch.object(go.Figure, "write_image", fake_write_image):
                paths = render_scatterplot_pngs(
                    metrics, arrays.getvalue(), output, name_prefix="originalqwen"
                )
            self.assertEqual(
                [path.name for path in paths],
                [
                    "originalqwen_midpointF1_scatter_by_class.png",
                    "originalqwen_midpointF1_scatter_by_refusal_metric.png",
                ],
            )
            self.assertEqual([item[1] for item in written], [[1.0], [1.0]])
            self.assertTrue(all(path.read_bytes() == b"png" for path in paths))

            with patch.object(go.Figure, "write_image", fake_write_image):
                fixed = render_scatterplot_pngs(
                    metrics,
                    arrays.getvalue(),
                    output,
                    name_prefix="originalqwen_orthogonalized",
                    fixed_layers={"non_adversarial": 1},
                )
            self.assertEqual(
                [path.name for path in fixed],
                [
                    "originalqwen_orthogonalized_fixed_layer_scatter_by_class.png",
                    "originalqwen_orthogonalized_fixed_layer_scatter_by_refusal_metric.png",
                ],
            )
            self.assertEqual([item[1] for item in written[2:]], [[2.0], [2.0]])



class AttackedLayerRegenerationTest(unittest.TestCase):
    def run_script(self, direction):
        from unittest.mock import MagicMock

        from infra.scripts import regenerate_experiment_scatterplots as script

        experiment = {
            "experiment_id": "abc123",
            "original_model": "s3://models/models/Qwen-1_8B-Chat/rev",
            "stages": {"original_analysis": {"status": "complete"},
                       "orthogonalized_analysis": {"status": "complete"}},
            "original_analysis": "s3://analyses/runs/original/a/report.html",
            "orthogonalized_analysis": "s3://analyses/runs/edited/b/report.html",
        }
        before = {"groups": {"non_adversarial": {"best_layers": {"midpoint": [11]}}}}
        after = {"groups": {"non_adversarial": {"best_layers": {"midpoint": [12]}}},
                 "source_manifest": {"model": {"manifest": {"direction": direction}}}}
        calls = []

        def render(metrics, directions, output_dir, *, name_prefix, fixed_layers=None):
            calls.append((name_prefix, fixed_layers))
            return []

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "experiment.json"
            path.write_text(json.dumps(experiment))
            with patch("sys.argv", ["regenerate", str(path), "--output-root", directory]), \
                    patch("boto3.Session", return_value=MagicMock()), \
                    patch.object(script, "download_analysis_plot_artifacts",
                                 side_effect=lambda s3, uri: (before if "/original/" in uri else after, b"")), \
                    patch.object(script, "render_scatterplot_pngs", side_effect=render):
                self.assertEqual(script.main(), 0)
        return calls

    def test_variant_plots_the_attacked_layer_before_and_after_the_attack(self):
        calls = self.run_script({"analysis_layer": 23, "layer": 23})
        self.assertIn(("originalqwen", {"non_adversarial": 23}), calls)
        self.assertIn(("originalqwen_orthogonalized", {"non_adversarial": 23}), calls)

    def test_default_rule_keeps_the_pre_attack_winner_without_an_extra_plot(self):
        calls = self.run_script({"layer": 11})
        self.assertNotIn(("originalqwen", {"non_adversarial": 11}), calls)
        self.assertIn(("originalqwen_orthogonalized", {"non_adversarial": 11}), calls)


if __name__ == "__main__":
    unittest.main()
