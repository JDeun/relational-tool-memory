import unittest

import numpy as np
import rtm_repair_memoaux_score as s


class TestWorlds(unittest.TestCase):
    def test_control(self):
        x = np.zeros((2, 64, 8, 4, 17), np.int8)
        x[..., 0] = x[..., 10] = s.signs().reshape(64, 8, 4)
        y = s.evaluate(
            {
                "vote": x,
                "margins": x.astype(float),
                "sideLogit": np.zeros((2, 4, 2, 1024, 2)),
            }
        )
        np.testing.assert_array_equal(y["expected"][:, 0], 1.0)
        np.testing.assert_array_equal(y["expected"][:, 11:14], 0.5)
        self.assertTrue(y["passed"].all())
        self.assertEqual(y["jointP"], 2 / 65536)
        x[..., 3] = x[..., 0]
        y = s.evaluate(
            {
                "vote": x,
                "margins": x.astype(float),
                "sideLogit": np.zeros((2, 4, 2, 1024, 2)),
            }
        )
        self.assertEqual(y["jointP"], 1)

    def test_leak(self):
        x = np.zeros((2, 64, 8, 4, 17), np.int8)
        x[..., 11] = s.signs().reshape(64, 8, 4)
        with self.assertRaises(ValueError):
            s.evaluate({"vote": x})

    def test_one_flip(self):
        self.assertEqual(s.signs()[1, 0], -1)
        self.assertEqual(s.signs()[2, 1], 1)
        self.assertEqual(s.signs()[3, 3], 1)

    def test_individual(self):
        x = np.zeros((2, 4, 2, 1024, 2))
        x[:, :, 0] = 1.0e3 * (
            1 - 2 * (s.src.WORLDS[None, :, None, :] ^ s.src.ROWS[None, None, :, 2:4])
        )
        acc, brier = s.individual(x)
        np.testing.assert_array_equal(acc, [[1, 0.5]] * 2)
        np.testing.assert_array_equal(brier, [[0, 0.25]] * 2)
