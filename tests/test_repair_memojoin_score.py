import unittest

import numpy as np
import rtm_repair_memojoin_score as s


class TestWorlds(unittest.TestCase):
    def test_control(self):
        x = np.zeros((2, 32, 8, 4, 14), np.int8)
        x[..., 0] = x[..., 8] = s.signs().reshape(32, 8, 4)
        y = s.evaluate({"vote": x, "margins": x.astype(float)})
        np.testing.assert_array_equal(y["expected"][:, 0], 1.0)
        np.testing.assert_array_equal(y["expected"][:, 9:12], 0.5)
        self.assertTrue(y["passed"].all())
        self.assertEqual(y["jointP"], 2 / 256)
        x[..., 2] = x[..., 0]
        y = s.evaluate({"vote": x, "margins": x.astype(float)})
        self.assertEqual(y["jointP"], 1)

    def test_leak(self):
        x = np.zeros((2, 32, 8, 4, 14), np.int8)
        x[..., 9] = s.signs().reshape(32, 8, 4)
        with self.assertRaises(ValueError):
            s.evaluate({"vote": x})

    def test_one_flip(self):
        self.assertEqual(s.signs()[1, 0], -1)
        self.assertEqual(s.signs()[2, 1], 1)
        self.assertEqual(s.signs()[3, 3], 1)
