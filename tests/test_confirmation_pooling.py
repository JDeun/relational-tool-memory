import itertools
import math
import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_pooling as p


class PoolTest(unittest.TestCase):
    def test_enumeration(self):
        x = np.linspace(-5, 4, 8)
        a = np.array(list(itertools.product([0, 1], repeat=8)))
        prior = np.array([1 / (9 * math.comb(8, int(n))) for n in a.sum(1)])
        mass = np.exp(a @ x) * prior
        _, other, post = p.pool(x)
        np.testing.assert_allclose(post, mass @ a / mass.sum(), atol=1e-13, rtol=0)
        for j in range(8):
            altered = x.copy()
            altered[j] += 3
            self.assertAlmostEqual(p.pool(altered)[1][j], other[j])

    def test_causality_and_permutation(self):
        rng = np.random.default_rng(5503)
        a = rng.normal(size=(8, 3, 8))
        order = rng.permutation(8)
        out = p.policies(a)
        np.testing.assert_allclose(
            out[:, :7, order], p.policies(a[order])[:, :7], atol=1e-13, rtol=0
        )
        for k in range(0, 8, 2):
            alt = a.copy()
            alt[..., k:] = 30
            np.testing.assert_array_equal(
                out[..., : k + 2], p.policies(alt)[..., : k + 2]
            )
        self.assertTrue((out[1, 6] >= out[0, 6] ** 2 - 1e-14).all())
        self.assertAlmostEqual(
            float(out[0, 6, 0, 0, 4]), float(out[0, 1, 1:, 0, 4].mean())
        )

    def test_boundaries(self):
        for x in (np.zeros(8), np.full(8, -1000.0), np.full(8, 1000.0)):
            for value in p.pool(x):
                self.assertTrue(((value >= 0) & (value <= 1)).all())
        with self.assertRaises(ValueError):
            p.pool(np.zeros(7))
