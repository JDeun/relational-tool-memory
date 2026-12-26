"""Brute-force all selectors on a small panel to check the bound."""

import unittest
from itertools import product

import numpy as np
from rtm_repair_memostillbound_score import bounds


class Envelope(unittest.TestCase):
    def test_brute(self):
        rng = np.random.default_rng(18)
        n, m, k = 64, 3, 4
        a, b = [rng.random((n, m, k)) > 0.5 for _ in range(2)]
        y = rng.random((n, k)) > 0.5
        keep = np.ones((n, k), bool)
        keep[np.arange(n), rng.integers(k, size=n)] = False
        output = bounds(a, b, y, keep)
        fixed, free = np.zeros((2, n), bool)
        for rules in product(range(m), repeat=k):
            x = a[:, rules, np.arange(k)]
            z = b[:, rules, np.arange(k)]
            improves = ((x == y) | ~keep).all(-1) & ((z != y) & keep).any(-1)
            free |= improves
            if len(set(rules)) == 1:
                fixed |= improves
        np.testing.assert_array_equal(output["fixed"], fixed)
        np.testing.assert_array_equal(output["free"], free)

    def test_same_and_boundary(self):
        internal = np.zeros((256, 8, 8), bool)
        target = np.zeros((256, 8), bool)
        keep = np.ones_like(target)
        keep[:, 4] = False
        for count in (0, 5, 6):
            direct = internal.copy()
            direct[:count, :, 6] = True
            out = bounds(internal, direct, target, keep)
            np.testing.assert_array_equal(
                out["counts"], [8 * count, count, count, count]
            )
            np.testing.assert_array_equal(out["excluded"], count < 6)
