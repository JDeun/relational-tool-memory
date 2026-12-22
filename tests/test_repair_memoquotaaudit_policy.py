import unittest

import numpy as np
import rtm_repair_memoquotaaudit_policy as p


class ActionCausality(unittest.TestCase):
    def test_boundary(self):
        table = np.full((2,) * 6 + (3, 3, 2), 1, dtype=int)
        table[..., 1] = np.arange(3)[:, None] + 1
        a = np.zeros((2, 3, 5), int)
        a[:, 1, 0] = 1
        x = np.zeros((2, 4, 8, 6), int)
        x[:, :, 4:, 0] = 1
        base = p.decide(table, x, a)["actions"]
        self.assertEqual(base.shape, (2, 4, 8, 6, 3, 2))
        a[0, 1, 4] = 1
        alt = p.decide(table, x, a)["actions"]
        np.testing.assert_array_equal(base[:, :2], alt[:, :2])
        np.testing.assert_array_equal(base[1], alt[1])
        self.assertTrue((base[0, 2, 4:, 2, :, 1] != alt[0, 2, 4:, 2, :, 1]).all())
        with self.assertRaises(ValueError):
            p.decide(table * -1, x, a)

    def test_aliases(self):
        d = p.io.load(p.base.DEST, p.PINS[8062])
        y = p.io.load(p.base.file(8065, "policy"), p.PINS[8065])
        t = p.catalogue(d, y)
        self.assertEqual((t[..., 0, 0, 0] >= 0).sum(), 48)
        y["pred"][0, 3, 5, 1] += 1
        with self.assertRaises(AssertionError):
            p.catalogue(d, y)
