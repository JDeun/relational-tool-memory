import unittest

import numpy as np
from rtm_repair_memodaygradegate_policy import interpolate
from rtm_repair_memodaygradegate_score import gates


class Graded(unittest.TestCase):
    def test_neutral_and_zero(self):
        a = np.full((16, 16), -0.25)
        d = np.ones((9, 16, 16))
        d[2] = 0
        np.testing.assert_array_equal(
            interpolate(a, d, 0.0), np.broadcast_to(a, d.shape)
        )
        for q in (0.125, 0.5, 1.0):
            result = interpolate(a, d, q)
            np.testing.assert_array_equal(result[4], a)
            np.testing.assert_array_equal(result[2], a)
            np.testing.assert_array_equal(result[0], q - 0.25 * (1 - q))
        with self.assertRaises(ValueError):
            interpolate(a, d, -0.2)
        with self.assertRaises(ValueError):
            interpolate(a, d, np.nan)

    def test_joint_conditions(self):
        g = np.full((2, 3, 2, 10), 8.0)
        ci = np.ones(g.shape + (2,))
        h = np.array([True, False])
        np.testing.assert_array_equal(gates(g, ci, h, True), [h, h])
        g[0, 0, 1, 3] = -1.01
        active, unique = gates(g, ci, h, True)
        self.assertTrue(active[0] and not unique[0])
        ci[0, 0, 0, 1, 0] = 0.0
        self.assertFalse(gates(g, ci, h, True)[0].any())
