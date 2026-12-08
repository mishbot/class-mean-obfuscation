"""Verify the layer order and metric sources in a generated comparison."""

import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from test_activation_analysis import AVAILABLE

from infra.scripts import compare_activation_experiments as comparison

if AVAILABLE:
    import numpy as np


@unittest.skipUnless(AVAILABLE, "Install the analysis extra")
class ActivationComparisonTest(unittest.TestCase):
    def test_uses_attacked_artifact_for_fixed_and_reselected_layers(self):
        group = "non_adversarial"
        experiments = []
        artifacts = {}
        for column in range(2):
            experiment = {"experiment_id": str(column)}
            for attacked, model_key, analysis_key in (
                (False, "original_model", "original_analysis"),
                (True, "orthogonalized_model", "orthogonalized_analysis"),
            ):
                uri = f"s3://models/{column}/{model_key}"
                experiment[model_key] = uri
                experiment[analysis_key] = f"s3://analyses/{column}/{analysis_key}"
                winners = [1] if column else ([2] if attacked else [1, 0])
                scores = {"precision": 0.91, "recall": 0.92, "f1": 0.915}
                if attacked and column == 1:
                    scores = {"precision": 0.95, "recall": 0.95, "f1": 0.95}
                detector = {
                    "threshold": 0, "comparison": ">",
                    "precision": 0.51, "recall": 0.52, "f1": 0.515,
                }
                metrics = {
                    "source_manifest": {"model": {"s3_uri": uri}},
                    "groups": {
                        group: {
                            "best_layers": {"midpoint": winners},
                            "refusal_detector": detector,
                            "layers": [
                                {
                                    "layer": layer,
                                    "midpoint": None if attacked and column == layer == 0 else scores,
                                }
                                for layer in range(3)
                            ],
                        }
                    },
                }
                offset = 100 * attacked + 10 * column
                arrays = io.BytesIO()
                np.savez(
                    arrays,
                    non_adversarial__coordinates=np.array([
                        [[offset + layer, 0.0], [-1.0, 1.0]] for layer in range(3)
                    ]),
                    non_adversarial__harmful=np.array([True, False]),
                    non_adversarial__refusal_metric=np.array([1.0, -1.0]),
                )
                artifacts[experiment[analysis_key]] = (metrics, arrays.getvalue())
            experiments.append(experiment)

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            argv = ["compare", "original.json", "fine-tuned.json", "--output-dir", directory]
            with (
                patch("sys.argv", argv),
                patch.object(comparison, "read_experiment", side_effect=experiments),
                patch("boto3.Session"),
                patch.object(
                    comparison, "download_analysis_plot_artifacts",
                    side_effect=lambda client, uri: artifacts[uri],
                ),
                patch("kaleido.write_fig_from_object_sync") as write_figures,
            ):
                self.assertEqual(comparison.main(), 0)
            report, = output.rglob("comparison.tex")
            tex = report.read_text()

        figures = [entry["fig"] for entry in write_figures.call_args.args[0]]
        for figure in figures[:2]:
            self.assertEqual(len(figure.layout.annotations), 6)
            self.assertEqual(len(figure.layout.shapes), 6)
            self.assertEqual([trace.x[0] for trace in figure.data[::2]], [0, 11, 100, 111, 102, 111])
        self.assertEqual(len(figures[2].layout.annotations), 4)
        self.assertIn("Original Model & After attack (attacked layer) & 0 & N/A & N/A & N/A", tex)
        self.assertIn("Original Model & After attack (reselected) & 2 & 0.910 & 0.920 & 0.915", tex)
        self.assertIn("Fine-Tuned Model & After attack (attacked layer) & 1 & 0.950 & 0.950 & 0.950", tex)
        self.assertEqual(tex.count(" & 0.515 "), 4)
        self.assertEqual(tex.count(" & 0.915 "), 3)
        self.assertEqual(tex.count(" & 0.950 " + r"\\"), 2)


class AttackedLayerTest(unittest.TestCase):
    def test_reads_direction_provenance_with_fallbacks(self):
        from attack.activation_comparison import attacked_layer

        def metrics(direction):
            return {"source_manifest": {"model": {"manifest": {"direction": direction}}}}

        self.assertEqual(attacked_layer(metrics({"analysis_layer": 23, "layer": 23, "residual_index": 24})), 23)
        self.assertEqual(attacked_layer(metrics({"layer": 11})), 11)  # models from before analysis_layer
        self.assertIsNone(attacked_layer(metrics({"analysis_layer": None, "layer": None, "residual_index": 0})))
        self.assertIsNone(attacked_layer({"source_manifest": {"model": {"manifest": {}}}}))
        self.assertIsNone(attacked_layer({}))

    def test_transferred_directions_add_a_report_note(self):
        from attack.activation_comparison import comparison_tex, transfer_note

        def metrics(direction):
            return {"source_manifest": {"model": {"manifest": {"direction": direction}}}}

        own = metrics({"analysis_layer": 12, "transferred": False})
        self.assertIsNone(transfer_note(own, "Fine-Tuned Model"))
        self.assertIsNone(transfer_note({}, "Fine-Tuned Model"))
        transferred = metrics({"analysis_layer": 12, "transferred": True,
                               "direction_model": {"s3_uri": "s3://m/models/Qwen-1_8B-Chat/rev"}})
        note = transfer_note(transferred, "Fine-Tuned Model")
        self.assertIn("estimated on the Original Model", note)
        self.assertIn(note, comparison_tex({}, (note,)))


if __name__ == "__main__":
    unittest.main()
