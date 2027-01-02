"""Exact checks for the history-wise ceiling and its martingale certificate."""

import unittest
from itertools import product

import numpy as np
import rtm_trust_cause_allowance_score as mod


class Allowance(unittest.TestCase):
    def test_tree(self):
        # Exhaustive actions on a depth-three tree (two observed levels before forced last).
        rng = np.random.default_rng(1747)
        mass = rng.dirichlet(np.ones(8))
        p = [mass.reshape(2**t, -1).sum(1) for t in range(4)]
        g = [rng.normal(size=(9, 2**t)) * p[t] for t in range(1, 4)]
        best = mod.optimal(g)
        for k in range(4):
            candidates = []
            for a in product((0, 1), repeat=6):
                left = k - np.repeat(a[:2], 4) - np.repeat(a[2:], 2)
                if np.isin(left, [0, 1]).all():
                    candidates.append(g[0] @ a[:2] + g[1] @ a[2:] + g[2] @ left)
            np.testing.assert_allclose(
                best[k], np.max(candidates, 0), rtol=0, atol=1e-13
            )
        value, _ = mod.audit.certificate(g, p)
        np.testing.assert_allclose(value, best[1], rtol=0, atol=1e-13)

    def test_probability_and_timing(self):
        p = mod.audit.distribution()
        np.testing.assert_allclose(p[-1], mod.plan.early.MASS, rtol=0, atol=1e-14)
        z = [np.zeros((1, 2**t)) for t in range(1, 9)]
        c = np.ones((1, 1, 256), np.uint8)
        mod.earned(z, c, 1)
        c[0, 0, 2] = 2
        with self.assertRaises(AssertionError):
            mod.earned(z, c, 1)
        with self.assertRaises(AssertionError):
            mod.earned(z, np.ones_like(c), 2)
