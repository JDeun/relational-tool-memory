"""Check cross-family exclusion and attribution against direct calculations."""

import unittest

import numpy as np
import rtm_trust_adjacency_score as test

t = test.study


class Adjacency(unittest.TestCase):
    def test_exclude(self):
        rng = np.random.default_rng(1270)
        groups = np.arange(16) % 4
        order = rng.permutation(16)
        x = rng.uniform(0.1, 0.9, (16, 5))
        for mode in ("same", "other"):
            w = t.make_weights(x, order, groups, mode)
            for j, i in enumerate(order):
                prior = order[:j]
                selected = (groups[prior] == groups[i]) == (mode == "same")
                hist = np.r_[prior[selected], i]
                expected = t.carry.weights(x[hist], np.arange(len(hist)), 1 / 16)[-1]
                np.testing.assert_allclose(w[i], expected, rtol=0, atol=1e-12)
                changed = x.copy()
                changed[prior[~selected]] = 1e-6
                changed[order[j + 1 :]] = 0.999
                changed[i, 3:] = 0.9
                np.testing.assert_array_equal(
                    t.make_weights(changed, order, groups, mode)[i, :3], w[i, :3]
                )

    def test_variance(self):
        rng = np.random.default_rng(1272)
        a, c = rng.uniform(size=(2, 32, 20))
        y = rng.integers(0, 2, 20)

        def moments(x):
            return np.stack([x.mean(0), (x * x).mean(0)], -1)

        out = test.components(moments(a), moments(c), y)
        np.testing.assert_allclose(
            out["total"], ((c - y) ** 2 - (a - y) ** 2).mean(0), rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(
            out["variance"], c.var(0) - a.var(0), rtol=0, atol=1e-12
        )
