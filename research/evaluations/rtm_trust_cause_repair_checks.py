"""Verify the common shrinkage envelope for both correction decisions."""

import unittest
from itertools import product

import numpy as np
import rtm_trust_cause_repair as repair


class Repair(unittest.TestCase):
    def test_maximum(self):
        rng = np.random.default_rng(1751)
        a, b, d = rng.random((3, 20))
        for i, j, y in product([0, 1], repeat=3):
            lo, hi = repair.range_of_gain(
                np.asarray(bool(i)),
                np.asarray(bool(j)),
                (d - y) ** 2,
                (a - y) ** 2,
                (b - y) ** 2,
            )
            curve = []
            for t in np.linspace(0, 1, 51):
                p = t * a + (1 - t) * b
                curve.append(((p if j else d) - y) ** 2 - ((p if i else d) - y) ** 2)
            np.testing.assert_allclose(hi, np.max(curve, 0), rtol=0, atol=1e-14)
            np.testing.assert_allclose(lo, np.min(curve, 0), rtol=0, atol=1e-14)
