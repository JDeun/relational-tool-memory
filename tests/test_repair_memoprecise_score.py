import unittest

import numpy as np
import rtm_repair_memoprecise_score as s


class Corrections(unittest.TestCase):
    def test_order(self):
        v = np.zeros((2, 64, 2, 2, 2, 17))
        for t in range(2):
            v[:, :, :, t, :, 0] = 1 - 2 * t
            v[:, :, :, :, t, 1] = 1 - 2 * t
        r = np.zeros((64, 3, 3))
        r[:, :, 1] = 1
        r[::4, 0, 1] = 0
        r[1::4, 1, 1] = 0
        y = s.evaluate({"runs": r}, {"vote": v}, [{"control": np.zeros((96, 4))}] * 2)
        np.testing.assert_allclose(y["overall"][0, :, :2], 1 - np.array(s.RATES))
        np.testing.assert_allclose(
            y["corrections"][0, 0, :, 0], [[0, 1, 1, 0], [1, 1, 0, 0]]
        )
        np.testing.assert_allclose(
            y["corrections"][1, 7, :, 1], [[1, 1, 0, 0], [0, 1, 1, 0]]
        )
        np.testing.assert_array_equal(y["improve"], False)

    def test_half(self):
        v = np.zeros((2, 64, 2, 2, 2, 17))
        np.testing.assert_allclose(s.regime(v, 0.2, 0.3), 0.5)

    def test_missing(self):
        with self.assertRaises(ValueError):
            s.evaluate({}, {"vote": np.zeros(1)}, [])
