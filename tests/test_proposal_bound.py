import itertools
import unittest

import numpy as np
import rtm_carry_online_budget_proposal_bound as trial


class TestBound(unittest.TestCase):
    def test_fractional(self):
        r = trial.bound(np.array([[0.0, 0.1, -0.1]]), np.array([[0.0, 0.05, 0.25]]))
        self.assertAlmostEqual(r["safeHigh"], 0.15)
        self.assertAlmostEqual(r["cost"], 0.10)
        self.assertAlmostEqual(r["safeLow"], 0)
        np.testing.assert_allclose(r["mix"], [[0, 0.5, 0.5]])

    def test_vertices(self):
        rng = np.random.default_rng(5289)
        for _ in range(35):
            l, h = rng.integers(-3, 4, (2, 3, 3)).astype(float)
            l[:, 0] = h[:, 0] = 0
            pairs = [
                (l[np.arange(3), a].mean(), h[np.arange(3), a].mean())
                for a in itertools.product(range(3), repeat=3)
            ]
            values = [y for x, y in pairs if x >= 0]
            values.extend(
                (a * d - c * b) / (a - c)
                for a, b in pairs
                for c, d in pairs
                if a > 0 > c
            )
            self.assertAlmostEqual(trial.bound(l, h)["upper"], max(values))

    def test_known_orientations(self):
        x = np.zeros((512, 9, 3, 2))
        x[:, :, 1:, 0] = [2, 1]
        x[:, :, :, 1] = 1
        out = trial.payoff(np.ones((512, 9)) / 18, x)
        np.testing.assert_allclose(out, [[0, 0.01, -0.985], [0, 0.10, -0.85]])

    def test_archive_table_and_shared_prefix(self):
        sample = trial.old.draw(np.ones((512, 9)), 21)
        v = np.zeros((512, 9, 3, 2), dtype=int)
        p = trial.observed(
            sample, v, [0, 1, [[0, 0], [0, 0]]], [[1, 0, 0, 0], [0, 0, 0, 1]]
        )
        np.testing.assert_array_equal(p, [1.0, 0.0, 0.0])
