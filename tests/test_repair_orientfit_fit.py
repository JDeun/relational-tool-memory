import unittest

import numpy as np
import rtm_repair_orientfit_check as check
import rtm_repair_orientfit_fit as p


class Fit(unittest.TestCase):
    def test_layout(self):
        block = np.tile(np.arange(40)[:, None] * 100 + np.arange(40), (4, 1, 1))
        g, q = p.separate(block)
        for n, (i, j) in enumerate(p.PAIRS):
            self.assertEqual(
                set(g[n, 0, :, 0] // 100), {2 * i, 2 * i + 1, 2 * j, 2 * j + 1}
            )
            keep = q[n, :, 0, 0] // 100
            self.assertFalse(np.isin(keep // 2, [i, j]).any())
            np.testing.assert_equal(keep % 2, np.tile([0, 1], 18))

    def test_direct(self):
        x = np.random.default_rng(7126).normal(size=(4, 40, 12))
        g, q = p.separate(x @ x.transpose(0, 2, 1))
        a, b = p.design(g, q)
        np.testing.assert_allclose(a, check.features(g), atol=1e-12)
        np.testing.assert_allclose(b, check.query(g, q), atol=1e-12)
        for idx, polarity in (([1, 0, 3, 2], 1), ([2, 1, 0, 3], -1), ([2, 3, 0, 1], 1)):
            np.testing.assert_allclose(
                p.orientation(g[:, :, idx][:, :, :, idx]), a * polarity, atol=1e-12
            )

    def test_minimum(self):
        z = np.array([[1, 0], [2, 1], [1, 2], [-1, 0]], float)
        b = p.solve(z)
        np.testing.assert_allclose(
            z.T @ (1 / (1 + np.exp(z @ b))) / len(z), p.RIDGE * b, atol=1e-10
        )
        np.testing.assert_allclose(p.solve(-z), -b, atol=1e-11)
