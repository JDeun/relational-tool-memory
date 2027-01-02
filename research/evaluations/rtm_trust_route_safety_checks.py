"""Validate the necessary conditions against exhaustive feasible selections."""

import unittest
from itertools import product

import numpy as np
import rtm_trust_route_safety as bound


class Safety(unittest.TestCase):
    def test_exhaustive(self):
        rng = np.random.default_rng(131501)
        costs = rng.random((5, 4))
        gain = rng.normal(size=(5, 4))
        ok = rng.random((5, 4)) > 0.4
        ok[:, 0] = True
        target = np.where(ok, costs, np.inf).min(1).mean() + 0.06
        best, keep, _ = bound.restrict(costs, ok, target)
        top = bound.ceiling(gain, keep)
        idx = np.arange(5)
        truth = np.zeros_like(ok)
        for actions in product(range(4), repeat=5):
            if ok[idx, actions].all() and costs[idx, actions].mean() <= target:
                truth[idx, actions] = True
                self.assertTrue((best <= costs[idx, actions]).all())
                self.assertLessEqual(gain[idx, actions].sum(), top + 1e-12)
        np.testing.assert_array_equal(keep, truth)

    def test_pair_indexing(self):
        x, y = np.random.default_rng(131502).normal(size=(2, 128, 64))
        v = bound.combine(x, y)
        for i, a in enumerate((x, y)):
            for j, c in enumerate((x, y)):
                np.testing.assert_allclose(
                    v[:, 2 * i + j], (a[::2] + c[1::2]).sum(1), atol=1e-12, rtol=0
                )
