import unittest

import numpy as np

from research.runtime.rtm_minimax_revision import minimax_revision


class RegretTest(unittest.TestCase):
    def test_grid(self):
        rng = np.random.default_rng(5505)
        q, r, u, v = rng.random((4, 100))
        z = minimax_revision(q, r, u, v)
        lo, hi = np.minimum(q, r), np.maximum(q, r)
        self.assertTrue(((lo <= z) & (z <= hi)).all())
        x = lo + (hi - lo) * np.linspace(0, 1, 4001)[:, None]

        def loss(a):
            return np.maximum(
                *((a - y) ** 2 - (np.clip(y, lo, hi) - y) ** 2 for y in (u, v))
            )

        diff = loss(x).min(0) - loss(z)
        self.assertTrue(((diff >= -1e-14) & (diff <= 0.00025)).all())
        for t in np.linspace(0, 1, 21):
            y = t * u + (1 - t) * v
            regret = (z - y) ** 2 - (np.clip(y, lo, hi) - y) ** 2
            self.assertTrue((regret <= loss(z) + 1e-14).all())

    def test_symmetry(self):
        a = np.random.default_rng(5506).random((4, 40))
        z = minimax_revision(*a)
        np.testing.assert_array_equal(z, minimax_revision(*a[[1, 0, 3, 2]]))
        np.testing.assert_allclose(
            1 - z, minimax_revision(*(1 - a)), atol=1e-14, rtol=0
        )

    def test_rollback(self):
        result = minimax_revision(0.4, 0.7, [0.1, 0.8, 0.2, 0.5], [0.3, 0.9, 0.4, 0.5])
        np.testing.assert_array_equal(result, [0.4, 0.7, 0.4, 0.5])
        self.assertEqual(minimax_revision(0.6, 0.6, 0.1, 0.8), 0.6)
        with self.assertRaises(ValueError):
            minimax_revision(0.4, 1.2, 0.5, 0.1)
