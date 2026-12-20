"""Exhaustive small-world checks of the fixed-topic trust ceiling."""

import unittest
from itertools import product

import numpy as np
from rtm_repair_center_bound import ceiling, value


class TestLimit(unittest.TestCase):
    def test_exhaustive_actions(self):
        q = np.array(
            [
                [[0.21, 0.02], [0.13, 0.32], [0.3, 0.02]],
                [[0.1, 0.32], [0.2, 0.05], [0.03, 0.3]],
            ]
        )
        for n in (2, 3, 4):
            scores = []
            for g in product(range(2), repeat=3):
                score = np.zeros(2)
                for h, w, a, b, t in np.ndindex(3, 2, 2, 2, 4):
                    links = (a, b)
                    right = ((t >= n) ^ links[g[h]]) == links[w]
                    score += q[:, h, w] * (0.875 if right else 0.5) / 16
                scores.append(score)
            scores = np.array(scores)
            hidden, known = ceiling(n / 4, q)
            self.assertAlmostEqual(hidden, scores.mean(-1).max())
            self.assertAlmostEqual(known, scores.max(0).mean())
            if n > 2:
                self.assertGreater(known, hidden)

    def test_weak_or_invalid_conditions(self):
        for q in (
            np.zeros((2, 1, 2)),
            np.array([[[-1, 2]]]),
            np.array([[[0.9, np.nan]]]),
        ):
            with self.assertRaises(ValueError):
                ceiling(0.7, q)
        with self.assertRaises(ValueError):
            ceiling(0.49, np.array([[[0.5, 0.5]]]))
        self.assertEqual(value(0.5, 0.9), 0.6875)
        self.assertEqual(value(1, 1), 0.875)
