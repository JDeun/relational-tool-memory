import unittest

import numpy as np
import rtm_carry_online_budget_agreement_bound as trial


class TestBounds(unittest.TestCase):
    def test_incompatible_thresholds(self):
        v = trial.solve({"a": np.array([-0.7, 1.0, 0]), "b": np.array([0.3, -1.0, 0])})
        self.assertEqual(v["decision"], "impossible")
        self.assertLessEqual(v["lower"], -0.2 + 1e-14)
        self.assertGreaterEqual(v["upper"], -0.2 - 1e-14)

    def test_convex_cells(self):
        row = np.array([0.2, -0.1, 1.2, -0.6, 0.6, -1.0, 0.0])
        np.testing.assert_allclose(trial.maximize(row), [1.0, 0.6, 0.0])
        v = trial.solve({"a": row})
        self.assertEqual(v["decision"], "possible")
        self.assertAlmostEqual(v["upper"], 1.06)

    def test_random_box(self):
        rng = np.random.default_rng(5295)
        grid = np.linspace(0, 1, 61)
        x, y = np.meshgrid(grid, grid)
        pts = np.stack([x.ravel(), y.ravel()])
        for _ in range(6):
            a = rng.normal(size=(5, 5))
            v = trial.solve({str(i): row for i, row in enumerate(a)})
            oracle = (a @ np.vstack([np.ones(pts.shape[1]), pts, pts**2])).min(0).max()
            self.assertGreaterEqual(v["upper"] + 1e-10, oracle)
            self.assertAlmostEqual(
                trial.evaluate(a, np.array(v["table"])).min(), v["lower"]
            )
