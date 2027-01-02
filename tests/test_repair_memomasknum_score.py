import unittest

import numpy as np
import rtm_repair_memomasknum_score as s


class Corrections(unittest.TestCase):
    def test_order(self):
        v = np.zeros((2, 64, 2, 2, 2, 19))
        for t in range(2):
            v[:, :, :, t, :, 0] = 1 - 2 * t
            v[:, :, :, :, t, 1] = 1 - 2 * t
        r = np.zeros((64, 3, 3))
        r[:, :, 1] = 1
        r[::4, 0, 1] = 0
        r[1::4, 1, 1] = 0
        y = s.evaluate(
            {"runs": r}, {"vote": v}, [{"control": np.zeros((2, 120, 4))}] * 2
        )
        np.testing.assert_allclose(y["overall"][0, :, :2], 1 - np.array(s.RATES))
        np.testing.assert_allclose(
            y["corrections"][0, 0, :, 0], [[0, 1, 1, 0], [1, 1, 0, 0]]
        )
        np.testing.assert_allclose(
            y["corrections"][1, 7, :, 1], [[1, 1, 0, 0], [0, 1, 1, 0]]
        )
        np.testing.assert_array_equal(y["keep"], False)
        self.assertEqual(y["adjusted"].shape, (2, 3))
        self.assertEqual(y["againstDirect"].shape, (2, 14))
        self.assertEqual(y["noisy"].shape, (2, 3, 2))
        control = np.zeros((2, 120, 4))
        control[1, :7, 3] = 1
        o = s.evaluate(
            {"runs": r},
            {"vote": v},
            [{"control": control}, {"control": np.zeros_like(control)}],
        )
        np.testing.assert_array_equal(o["preserved"], [False, True])

    def test_half(self):
        v = np.zeros((2, 64, 2, 2, 2, 19))
        np.testing.assert_allclose(s.regime(v, 0.2, 0.3), 0.5)

    def test_missing(self):
        with self.assertRaises(ValueError):
            s.evaluate({}, {"vote": np.zeros(1)}, [])
