import unittest

import numpy as np
import rtm_carry_online_budget_stream_shrinkage as m


class ShrinkageTests(unittest.TestCase):
    def test_empty_and_exact(self):
        a = np.zeros((4, 2, 24))
        np.testing.assert_array_equal(m.estimates(a), 0)
        a[:, 0, :2] = [1, 3]
        a[:, 1, :2] = [-0.5, 3.5]
        r = m.estimates(a)
        np.testing.assert_array_equal(r[0, 0, :3], [0, 1, 0.75])
        np.testing.assert_array_equal(r[-1], 0.75)
        np.testing.assert_array_equal(r[m.BASE], m.refit.pooled(a))
        a[0, 0, 0] = -1
        with self.assertRaises(ValueError):
            m.estimates(a)

    def test_tie_and_missing_fold(self):
        x = np.zeros((len(m.GRID), 4))
        x[0] += 0.9e-12
        np.testing.assert_array_equal(m.choose(x), len(x) - 1)
        x[0, 1] += 1e-12
        self.assertEqual(m.choose(x)[1], 0)
        ds = np.random.default_rng(5376).random((4, 4, 2, 24))
        gains, _, _, rates = m.fit(ds)
        ds[2] *= 10
        other = m.fit(ds)[3]
        np.testing.assert_array_equal(other[2], rates[2])
        np.testing.assert_array_equal(gains[:, m.BASE], 0)

    def test_exact_validation_loss(self):
        rng = np.random.default_rng(42)
        y = rng.random((4, 4, 24))
        stats = np.stack([np.ones_like(y), y], 2)
        gains, _, _, r = m.fit(stats)
        for i in range(4):
            losses = ((r[i] - y[i]) ** 2).sum(-1)
            np.testing.assert_allclose(gains[i], losses[m.BASE] - losses, atol=1e-13)
