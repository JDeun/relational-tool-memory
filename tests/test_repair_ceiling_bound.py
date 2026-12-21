import itertools
import unittest

import numpy as np
import rtm_repair_ceiling_bound as bounds
import rtm_repair_ceiling_decision as trial


class GateCeiling(unittest.TestCase):
    def test_small_exhaustive(self):
        rng = np.random.default_rng(6788)
        for _ in range(10):
            a, d = rng.integers(-1, 2, size=(2, 4))
            e = rng.uniform(-0.2, 0.2, size=4)
            result = bounds.limit(a, d, e)
            best = np.full(5, -1.0)
            # Exhaustive enumeration over all changed actions and masks.
            for act in itertools.product([-1, 0, 1], repeat=4):
                edits = np.sum(a != act)
                for gate in itertools.product([0, 1], repeat=4):
                    gain = 0.21375 * np.mean(np.asarray(gate) * (np.array(act) - d) * e)
                    best[edits] = max(best[edits], gain)
            self.assertAlmostEqual(result["upper"], best[0])
            self.assertAlmostEqual(result["revised"], best.max())
            self.assertEqual(
                result["needed"], (np.maximum.accumulate(best) < 0.01 - 1e-12).sum()
            )

    def test_impossible(self):
        out = bounds.limit(np.ones(7), np.ones(7), np.ones(7))
        self.assertEqual(out["needed"], 8)
        self.assertEqual(out["revised"], 0.0)

    def test_axes(self):
        signs = np.ones((2, 2, 7, 8, 2, 48, 4, 2, 16), np.int8)
        signs[1, 0, 1, 5, 0, 9, 1, 0, 8] = -1
        e = np.zeros((48, 4, 2, 16))
        e[9, 1, 0, 8] = -0.6
        result = bounds.bound(signs, e)
        expected = np.zeros((2, 2, 2, 2, 4))
        expected[1, 0, 1, 0] = 0.4275 * 0.6 / bounds.N
        np.testing.assert_allclose(result["upper"], expected)

    def test_known_single_opponent(self):
        upper = np.full((2, 2, 2, 2, 2, 4), 0.015)
        edits = np.zeros_like(upper, dtype=int)
        upper[1, 0, 0, 1, 0, 3] = 0.002
        edits[1, 0, 0, 1, 0, 3] = 150
        out = trial.decide(upper, edits)
        self.assertEqual(out["edits"].sum(), 150)
        self.assertTrue(out["reject"][1, 0])
        self.assertEqual(out["reject"].sum(), 1)
