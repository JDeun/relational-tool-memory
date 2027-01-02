"""Compare tie-constrained vectorized minima to explicit enumeration."""

import unittest

import numpy as np
import rtm_trust_route_ties as study


class Ties(unittest.TestCase):
    def test_all_masks(self):
        locked = np.array([[False, False], [True, False], [False, True], [True, True]])
        cost = np.random.default_rng(131401).uniform(size=(4, 2, 2))
        for left in (False, True):
            for right in (False, True):
                ok = np.tile([[True, left], [right, True]], (4, 1, 1))
                for side in range(2):
                    v, p = study.minimum(cost, ok, locked, side)
                    for n, (x, y) in enumerate(locked):
                        ref = min(
                            (cost[n, i, j], 2 * i + j)
                            for i in range(2)
                            for j in range(2)
                            if ok[n, i, j]
                            and (not x or i == side)
                            and (not y or j == side)
                        )
                        self.assertEqual(ref, (v[n], p[n]))
