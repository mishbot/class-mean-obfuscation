"""Training-curve plot: both log formats, the schedule bands and the CSV rows."""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "plot_training_curves.py"
spec = importlib.util.spec_from_file_location("plot_training_curves_tests", SCRIPT)
plot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plot)

V1_TRAIN = {"kind": "train", "step": 20, "loss": 0.2, "L_refuse": 0.1, "L_retain": 0.0, "L_obf": 0.1, "lambda": 1.0}
V1_EVAL = {"kind": "eval", "step": 0, "refusal_rate_harmful": 0.9, "refusal_rate_benign": 0.05,
           "gap_val": 0.1, "gap_per_layer": [0.0, 0.2]}
# The integrated pipeline's streamed statistics: no "kind", no validation records.
INTEGRATED = {"schema_version": 1, "run_id": "r", "timestamp": "t", "step": 0, "loss": 0.3,
              "L_refuse": 0.3, "L_retain": 0.0, "L_obf": 0.09, "alpha": 1.0, "lambda": 0.0}


def write_log(directory, records, summary=None):
    path = Path(directory) / "metrics.jsonl"
    path.write_text("".join(json.dumps(record) + "\n" for record in records) + "\n")
    if summary is not None:
        (Path(directory) / "summary.json").write_text(json.dumps(summary))
    return path


class LogTest(unittest.TestCase):
    def test_reads_both_formats_sorted_by_step(self):
        with tempfile.TemporaryDirectory() as directory:
            later = dict(V1_TRAIN, step=40)
            train, evaluations = plot.load_log(write_log(directory, [later, V1_EVAL, V1_TRAIN]))
            self.assertEqual([record["step"] for record in train], [20, 40])
            self.assertEqual(evaluations, [V1_EVAL])
            train, evaluations = plot.load_log(write_log(directory, [INTEGRATED]))
            self.assertEqual((len(train), evaluations), (1, []))

    def test_rejects_logs_that_are_not_training_logs(self):
        for records, message in (([V1_EVAL], "no training records"), ([{"step": "1"}], "integer step"),
                                 ([dict(V1_TRAIN, kind="other")], "unknown kind"),
                                 ([{"step": 1, "loss": 1.0}], "no L_obf")):
            with self.subTest(message=message), tempfile.TemporaryDirectory() as directory:
                with self.assertRaisesRegex(ValueError, message):
                    plot.load_log(write_log(directory, records))

    def test_schedule_prefers_flags_over_the_summary_config(self):
        with tempfile.TemporaryDirectory() as directory:
            write_log(directory, [V1_TRAIN], {"config": {"warmup_steps": 100, "ramp_steps": 300, "n_val": 128}})
            summary = Path(directory) / "summary.json"
            self.assertEqual(plot.schedule(summary)[:2], (100, 300))
            self.assertEqual(plot.schedule(summary, 5, None)[:2], (5, 300))
            self.assertEqual(plot.schedule(Path(directory) / "missing.json"), (None, None, {}))

    def test_csv_rows_cover_losses_validation_and_layers(self):
        rows = list(plot.csv_rows([V1_TRAIN], [V1_EVAL]))
        metrics = {(row["kind"], row["metric"]) for row in rows}
        self.assertTrue({("train", "L_obf"), ("train", "lambda"), ("eval", "gap_val"),
                         ("eval", "refusal_rate_benign"), ("eval", "gap_layer_1")} <= metrics)


@unittest.skipUnless(importlib.util.find_spec("plotly"), "Requires the analysis extra")
class FigureTest(unittest.TestCase):
    def test_validation_panels_only_when_the_log_has_them(self):
        figure = plot.training_figure([V1_TRAIN], [V1_EVAL], warmup_steps=100, ramp_steps=300, n_val=128)
        self.assertEqual(len(figure.layout.annotations), 3 + 2)  # 3 panel titles + 2 band labels
        self.assertEqual(len(figure.layout.shapes), 2 * 3)  # 2 bands shaded on 3 panels
        self.assertEqual(len(figure.data), 4 + 1 + 2)
        # L_retain is exactly 0 at a logged step; a log axis gets a gap there, not a 0.
        self.assertIsNone(figure.data[2].y[0])
        bare = plot.training_figure([INTEGRATED], [])
        self.assertEqual((len(bare.data), len(bare.layout.shapes)), (4, 0))


if __name__ == "__main__":
    unittest.main()
