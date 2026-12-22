import unittest

import numpy as np
import rtm_repair_memopersistcal_policy as p


class Select(unittest.TestCase):
    def test_neutral(self):
        a = np.full((2, 5, 9, 3), 0.4)
        a[0, :, 1, 1] -= 0.1
        a[1, :, 1, 2] += 0.01
        c, m = p.select(a)
        np.testing.assert_array_equal(c[:, :, :, 0, 1], 1)
        np.testing.assert_array_equal(c[0, :, :, 1, 2], 0.5)
        np.testing.assert_allclose(m[1, :, 1, 2], 1)

    def test_order(self):
        v = np.zeros((2, 3, 64, 2, 2, 2, 9))
        v[:, 0, ..., 0] = 1 - 2 * np.arange(2)
        v[:, 2, ..., 0] = 1 - 2 * np.arange(2)[:, None]
        x = p.policy({"vote": v, "rates": p.RATES})
        np.testing.assert_allclose(x["accuracy"][0, :, 0, 0], 1 - p.RATES[:, 1])
        self.assertEqual(x["choice"][0, 12, 0, 0, 0], 1)
        self.assertEqual(x["choice"][0, 0, 12, 0, 2], 1)
        self.assertEqual(x["choice"][0, 2, 2, 0, 2], 0.5)
        with self.assertRaises(ValueError):
            p.grid({"vote": v[1:]})
