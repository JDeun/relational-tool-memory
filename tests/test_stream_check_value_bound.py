import unittest

import numpy as np
import rtm_carry_online_budget_stream_check_value_bound as m


class Agreement(unittest.TestCase):
    def test_dissent_and_tie(self):
        z = np.ones((8, 6))
        z[1::2] = 0
        z[2, 4] = -1
        z[4, 0] = 0
        z[6, 5] = -1
        y = np.tile([[-1.0], [3.0]], (4, 1))
        a, b = m.upper(z, y)
        np.testing.assert_array_equal(b, [[1, 1, 1], [1, 0, 0], [0, 1, 0], [0, 0, 0]])
        np.testing.assert_array_equal(
            a[:, 0, -4:], [[-1, -1, -1, 3], [-1, 3, 3, 3], [3, -1, 3, 3], [3, 3, 3, 3]]
        )
        np.testing.assert_array_equal(a, m.upper(z[::-1], y[::-1])[0][::-1])

    def test_convex(self):
        rng = np.random.default_rng(3)
        z = rng.random((50, 6))
        y = rng.normal(size=(50, 2))
        a, _ = m.upper(z, y)
        for group, k in (([0, 5], 6), ([4, 5], 7), (list(range(6)), 8)):
            w = rng.dirichlet(np.ones(len(group)), 25)
            gap = ((z[::2, group] - z[1::2, group]) * w).sum(1)
            got = np.where(gap[:, None] > 0, y[::2], y[1::2])
            self.assertTrue((a[..., k] >= got).all())

    def test_bad_shape(self):
        with self.assertRaises(ValueError):
            m.upper(np.ones((3, 6)), np.ones((3, 1)))
