import unittest

import numpy as np
import rtm_carry_online_budget_stream_check_value_slope as m


class Slope(unittest.TestCase):
    def test_reversal(self):
        d = np.array([0.2, 0.1, 0.5, 0.7, 0.6, 0.2])
        h = np.array([10, 1, 8, 2, 4, 2])
        w, k = m.scores(d, h, d, (1.0, -0.5, 1.0))
        np.testing.assert_array_equal(k, [0, 2, 1])
        np.testing.assert_array_equal(w[0, :3], [0, 1, 1])
        np.testing.assert_array_equal(w[1, :2], [0, 0])

    def test_recover(self):
        rng = np.random.default_rng(34)
        y = rng.normal(size=(2, 2, 2, 8, 128, 32))
        d = rng.uniform(size=(2, 8, 128, 32))
        h = rng.integers(1, 64, size=d.shape)
        w, k = m.scores(d, h, d, (1.0, -0.5, 1.0))
        v, t, q, e = m.measure(y, w, k)
        np.testing.assert_allclose(v[..., :1] - v, t.sum(-1), atol=1e-13)
        self.assertEqual(q[..., 1, 2].sum(), 0)
        self.assertLess(e, 1e-13)

    def test_bad_slope(self):
        d = np.ones(2)
        with self.assertRaises(ValueError):
            m.scores(d, d, d, (1.0, 0.5, 1.0))
