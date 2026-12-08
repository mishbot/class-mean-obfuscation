"""Shared-projection Figure 3: one basis for every panel, own-basis fallback, shared axes."""

import importlib.util
from pathlib import Path
import unittest

AVAILABLE = all(importlib.util.find_spec(name) for name in ("numpy", "sklearn", "plotly"))
if AVAILABLE:
    import numpy as np

    SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "plot_shared_projection.py"
    spec = importlib.util.spec_from_file_location("plot_shared_projection_tests", SCRIPT)
    plot = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plot)


def panel(title, shift, seed, rows=40, hidden=6):
    """Harmful rows at +shift and harmless rows at -shift, with unit noise."""
    rng = np.random.default_rng(seed)
    features = rng.normal(size=(rows, hidden))
    labels = np.arange(rows) < rows // 2
    features[labels] += shift
    features[~labels] -= shift
    return title, features, labels, np.arange(rows)


@unittest.skipUnless(AVAILABLE, "Requires the analysis extra")
class SharedProjectionTest(unittest.TestCase):
    def setUp(self):
        along_first = np.eye(6)[0] * 3
        along_second = np.eye(6)[1] * 3
        # The second model separates its classes on another axis: the reference r cannot see it.
        self.panels = [panel("Original", along_first, 0), panel("Fine-tuned", along_second, 1)]

    def test_shared_basis_measures_every_panel_along_the_reference_direction(self):
        shared = plot.project_panels(self.panels)
        own = plot.project_panels(self.panels, basis="own")
        reference = self.panels[0]
        harmful, harmless = reference[1][reference[2]].mean(0), reference[1][~reference[2]].mean(0)
        self.assertAlmostEqual(shared[0]["separation"], float(np.linalg.norm(harmful - harmless)))
        self.assertLess(abs(shared[1]["separation"]), 1.0)
        self.assertGreater(own[1]["separation"], 5.0)
        # The reference panel is the same in both bases, and equals the analysis's own projection.
        np.testing.assert_allclose(shared[0]["coordinates"], own[0]["coordinates"])
        analysis = plot.project_layer(reference[1], reference[2]).coordinates
        np.testing.assert_allclose(shared[0]["coordinates"][:, 0], analysis[:, 0])
        # Each panel is centered at its own class-mean midpoint.
        for result in shared:
            coordinates, labels = result["coordinates"], result["harmful"]
            np.testing.assert_allclose(coordinates[labels].mean(0) + coordinates[~labels].mean(0), 0, atol=1e-9)
        self.assertEqual({result["gap"] > 0 for result in shared}, {True})
        with self.assertRaises(ValueError):
            plot.project_panels(self.panels, basis="other")

    def test_figure_shares_both_axes_across_panels(self):
        results = plot.project_panels(self.panels + [panel("A", np.eye(6)[0], 2), panel("B", np.eye(6)[0], 3)])
        figure = plot.projection_figure(results, layer=10, basis="shared")
        self.assertEqual(len(figure.data), 2 * 4)
        self.assertEqual(sum(trace.showlegend for trace in figure.data), 2)
        for axis in ("xaxis", "yaxis"):
            # Plotly links every axis to one anchor axis, which itself has no "matches".
            links = [figure.layout[f"{axis}{'' if i == 1 else i}"].matches for i in (1, 2, 3, 4)]
            self.assertEqual(links.count(None), 1)
            self.assertEqual(len(set(links) - {None}), 1)
        self.assertIn("residual index 11", figure.layout.title.text)
        self.assertTrue(figure.layout.annotations[0].text.startswith("Original (gap "))


if __name__ == "__main__":
    unittest.main()
