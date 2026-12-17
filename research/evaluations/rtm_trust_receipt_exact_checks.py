"""Small exact games including ties, rounded probabilities and poor tangents."""

import unittest
from fractions import Fraction
from itertools import combinations_with_replacement

import numpy as np
import rtm_trust_receipt_exact as e


class ExactTests(unittest.TestCase):
    def test_ties(self):
        keys = np.array([1, 0, 1])
        result = e.upper(keys, np.array([1, 2, 3]), np.array([-4, -2, 5]), 10)
        self.assertEqual((result["numerator"], result["denominator"]), ("7", "10"))
        self.assertFalse(
            e.upper(keys, np.array([0, 0, 1]), np.zeros(3, int), 2000)["below"]
        )

    def test_tangent(self):
        p = np.array([[[0.5, 0.25], [0.75, 0.5]]])
        y = np.array([[[1, 1], [0, 1]]])
        q = np.array([[[[1, 0], [0, 1]], [[0, 1], [1, 0]]]], dtype=float)
        ranks = np.array([[[[0, 1], [2, 1]], [[1, 1], [2, 0]]]])
        w = e.distribution([[1 / 3] * 3])
        self.assertEqual(w[0].tolist(), [e.W // 3 + 1, e.W // 3, e.W // 3])
        z = np.arange(8).reshape(q.shape) * (e.A // 8)
        args = e.tangent(p, q, y, w, z)
        result = e.upper(ranks, *args)
        bound = Fraction(int(result["numerator"]), int(result["denominator"]))
        for grid in combinations_with_replacement(range(5), 3):
            vals = []
            for flip in (-1, 0, 1):
                gain = Fraction()
                for i, h in np.ndindex(2, 2):
                    idx = (0, i, int(i == flip), h)
                    a = Fraction(grid[ranks[idx]], 4)
                    u = Fraction(p[0, i, h])
                    actual = int(y[0, i, h])
                    gain += (u - actual) ** 2 - (
                        u + a * (Fraction(q[idx]) - u) - actual
                    ) ** 2
                vals.append(gain / 4)
            self.assertLessEqual(
                sum(v * int(k) for v, k in zip(vals, w[0], strict=True)) / e.W, bound
            )
