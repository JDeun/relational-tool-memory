import unittest

import numpy as np
import rtm_repair_memopartial_policy as p
from test_repair_memotransfer_policy import example


class Partial(unittest.TestCase):
    def test_visibility(self):
        a, b = p.observable(0)
        c, d = p.observable(1)
        np.testing.assert_array_equal(a, c)
        self.assertGreater(abs(d - b).sum(), 0)
        for world in [b, d]:
            for side in (0, 1):
                vals = world.reshape(16, 2, 2).sum(2 - side)
                np.testing.assert_array_equal(a[side], vals)

    def test_budget(self):
        x = p.policy(example())
        np.testing.assert_array_equal(x["first"] + x["first"].T, 2)
        np.testing.assert_array_equal(x["learned"][x["first"] == 1], 0)
        np.testing.assert_array_equal(x["history"][0, :, 8], 1)
        for step in range(8):
            self.assertFalse(x["history"][step, :, : 8 - step].any())
        np.testing.assert_allclose(x["update"][:, 1], 1 - 2 * 0.39**2 * 0.61**2)

    def test_no_leaks(self):
        self.assertEqual(p.allocate(0, 2), 0)
        self.assertEqual(p.allocate(1, 2), 1)
        with self.assertRaises(ValueError):
            p.allocate(2, 3)
