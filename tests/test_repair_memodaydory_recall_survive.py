"""Independent exhaustive transfer masks and synthetic suffix reuse checks."""

import unittest
from itertools import product

import numpy as np
from rtm_repair_memodaydory_recall_survive import decide, replay


class Replay(unittest.TestCase):
    def test_all_pairs(self):
        for a, b, g in product(
            (-0.25, -0.1, 0.0, 0.1, 0.25),
            (-0.25, -0.1, 0.0, 0.1, 0.25),
            (-1.0, -0.25, 0.0, 0.25, 1.0),
        ):
            bit, strong, move, keep = decide(np.array([[a, b]]), np.array([g]))
            for i, (p, q) in enumerate(((a, b), (b, a))):
                if abs(p) >= 0.25:
                    expected = (p > 0, True, False, False)
                elif abs(q) >= 0.25 and g != 0:
                    expected = ((q > 0) ^ (g > 0), False, True, False)
                else:
                    expected = (p > 0, False, False, True)
                self.assertEqual(
                    tuple(t[0, i] for t in (bit, strong, move, keep)), expected
                )

    def test_only_active_survivors_diverge(self):
        o = np.full((8, 4, 2), 0.1)
        o[:, 0, 0] = 0.6
        g = np.ones((8, 4))
        g[0, 0] = 0
        scores = np.zeros((10, 8, 4, 2))
        scores[2, :, 1, 1] = 1
        y = np.ones(o.shape, bool)
        layout = np.arange(32).reshape(8, 4)
        r = replay(o, g, scores, y, layout)
        self.assertEqual(r["rows"], [7] + [6] * 7)
        self.assertEqual(r["advantage"], 8)
        self.assertEqual(r["transferErrors"], 7)
        self.assertEqual(len(r["activeSurvivors"]), 24)
        scores[3, 0, 0, 1] = 1
        with self.assertRaises(ArithmeticError):
            replay(o, g, scores, y, layout)
