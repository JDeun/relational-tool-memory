import unittest

import numpy as np
import rtm_repair_memodaydory_butterowl as b


class Budget(unittest.TestCase):
    def test_delta(self):
        rng = np.random.default_rng(983491)
        h = rng.dirichlet(np.ones(4), 32)
        v = rng.dirichlet(np.ones(4), 32) - h
        f, w = rng.random((2, 32, 4))
        p, g = b.slope(h, v, f, w).T

        def at(t):
            z = (h + t * v) * w
            return (z * f).sum(1) / z.sum(1)

        np.testing.assert_allclose(p, at(0))
        np.testing.assert_allclose(
            g, (at(0.00001) - at(-0.00001)) / 0.00002, atol=1.0e-8
        )

    def test_rows(self):
        rng = np.random.default_rng(983492)
        _, _, _, _, (i, j), _ = b.draw(rng, 16, 0)
        self.assertTrue((i != j).all())
        np.testing.assert_array_equal(i // 32, j // 32)
        np.testing.assert_array_equal(i % 8, j % 8)
        self.assertEqual(len(np.unique(i)), 128)
