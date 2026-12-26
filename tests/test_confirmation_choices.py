import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_choices as m


class Frozen(unittest.TestCase):
    def test_fields(self):
        self.assertEqual(len(set(m.NAMES)), 26)
        self.assertEqual(m.NAMES[18], "old_prev_other")
        self.assertEqual(m.NAMES[23], "gap/other")
        self.assertEqual(m.NAMES[20], "first")
        with self.assertRaises(ValueError):
            m.path(4)

    def test_allocations(self):
        g = np.arange(24.0).reshape(2, 12)
        w = np.array([[1, 0], [0, 1], [0.5, 0.25], [0.25, 0.5]])
        x = m.paired(g, w)
        np.testing.assert_array_equal(x[:, 0], [0, 19])
        np.testing.assert_array_equal(x[:, 8:20], g)
        np.testing.assert_array_equal(x[:, 21:24], g[:, [0, 7, 10]] * w[2, :, None])
        np.testing.assert_array_equal(x[:, 24], g[:, 0] * w[3])
        np.testing.assert_array_equal(x[:, 25], [0, 12])

    def test_paths(self):
        # Opposite answers would look perfect if averaged before scoring.
        h, b, k = np.array([[2, 2], [0, 1], [47, 47]])
        p = np.zeros((3, 13, 2))
        p[1] = 1
        p[:, 12] = 1
        mass = np.tile([0.5, 0.5, 0], (2, 2, 1))
        w = np.zeros((4, 256, 9))
        w[0, 2, :2] = [0.25, 0.75]
        v = m.accumulate(p, np.full(2, 0.5), mass, w, (h, b, k))
        np.testing.assert_array_equal(v[:, 2, 47, 0], -0.25)
        np.testing.assert_array_equal(v[0, 2, 47, 13], [-0.5, 0])
        self.assertFalse(v[:, :, :47].any())
        self.assertFalse(v[..., 20, :].any())
        self.assertFalse(v[..., 25, :].any())
        with self.assertRaises(ValueError):
            m.accumulate(p, np.full(2, 0.5), mass[:1], w, (h, b, k))
