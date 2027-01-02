"""Check the linear minimizer and certificates on tied and complementary orders."""

import unittest

import numpy as np
import rtm_carry_probe_return_bound as trial


class BoundTests(unittest.TestCase):
    def test_linear_oracle(self):
        rng = np.random.default_rng(186901)
        for n in range(2, 12):
            scores = rng.integers(0, 4, (4, n))
            bins = [np.unique(s, return_inverse=True)[1] for s in scores]
            g = rng.normal(size=n)
            minimum = min(
                [0.0] + [float(g[s >= t].sum()) for s in scores for t in set(s)]
            )
            self.assertAlmostEqual(float(g @ trial.vertex(g, bins)), minimum, places=12)

    def test_complementary(self):
        scores = np.array([[1.0, 0.0], [0.0, 1.0]])
        d = np.array([0.5, 0.5])
        t = np.array([0.75, -0.25])
        r = trial.bound(scores, d, t)
        self.assertAlmostEqual(r["mixtureUpper"], 0.25, places=10)
        same = trial.bound(scores * 0, d, t)
        self.assertAlmostEqual(same["mixtureUpper"], 0.0625, places=10)
        self.assertAlmostEqual(same["arbitrary"], 0.25)
        zero = trial.bound(scores, d * 0, t)
        self.assertAlmostEqual(zero["mixtureUpper"], 0.0, places=10)

    def test_mixture_improves_each_gate(self):
        scores = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        r = trial.bound(scores, np.full(3, 0.5), np.array([0.75, 0.75, -1.0]))
        self.assertGreater(r["mixtureLower"], max(r["individualUpper"]))
        self.assertAlmostEqual(r["mixtureLower"], 0.625 / 3, places=8)
        self.assertAlmostEqual(r["mixtureUpper"], 0.625 / 3, places=8)
