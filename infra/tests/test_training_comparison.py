"""Training-curve comparison: smoothing, the shared schedule and the plotted rows."""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "plot_training_comparison.py"
spec = importlib.util.spec_from_file_location("plot_training_comparison_tests", SCRIPT)
compare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare)


def write_run(directory, name, *, seed=0, warmup=100, ramp=300):
    folder = Path(directory) / name
    folder.mkdir()
    records = [{"kind": "train", "step": step, "loss": 0.1, "L_refuse": 0.1, "L_retain": 0.0 if step == 0 else 0.01,
                "L_obf": 0.1 / (step + 1), "lambda": 1.0} for step in range(0, 100, 20)]
    records += [{"kind": "eval", "step": step, "refusal_rate_harmful": 0.9, "refusal_rate_benign": 0.05,
                 "gap_val": 0.1} for step in (0, 50)]
    (folder / "metrics.jsonl").write_text("".join(json.dumps(record) + "\n" for record in records))
    config = {"seed": seed, "warmup_steps": warmup, "ramp_steps": ramp}
    (folder / "summary.json").write_text(json.dumps({"config": config}))
    return folder


class SmoothTest(unittest.TestCase):
    def test_centered_mean_skips_missing_and_zero_values(self):
        steps, values = compare.smooth([0, 1, 2, 3], [0.0, 1.0, None, 3.0], window=3)
        self.assertEqual(steps, [1, 3])
        self.assertEqual(values, [1.0, 3.0])


class FigureTest(unittest.TestCase):
    def test_shared_schedule_and_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            first, second = write_run(directory, "a"), write_run(directory, "b", seed=1)
            other = write_run(directory, "c", warmup=50)
            self.assertEqual(compare.schedule([first, second]), (100, 300))
            self.assertIsNone(compare.schedule([first, other]))
            spec = {"name": "test", "title": "t", "series": [("A", "#257de0", [first, second])]}
            figure, rows = compare.comparison_figure(spec)
        self.assertEqual(len(figure.data), 2 * len(compare.PANELS))
        self.assertEqual(sum(trace.showlegend for trace in figure.data), 1)
        self.assertEqual({row["seed"] for row in rows}, {0, 1})
        retain = [row for row in rows if row["metric"] == "L_retain" and row["run"] == "a"]
        self.assertNotIn(0, [row["step"] for row in retain])


if __name__ == "__main__":
    unittest.main()
