import unittest

import numpy as np
import rtm_repair_memotime_score as s


def simple():
    v = np.zeros((2, 7, 32, 8, 2, 2, 5), np.int8)
    return {
        "choices": v,
        "error": np.zeros((32, 2, 2, 2, 2)),
        "rates": s.p.RATES,
        "order": np.array(s.p.ORDER),
    }


class AccuracyTest(unittest.TestCase):
    def test_complete(self):
        z = simple()
        z["choices"][..., 4] = [[1, -1], [-1, 1]]
        y = s.evaluate(z)
        np.testing.assert_allclose(y["accuracy"][0, 0, :, 4], s.p.RATES)
        np.testing.assert_array_equal(y["adjusted"], 4 / 65536)
        self.assertTrue(y["passed"].all())

    def test_control(self):
        z = simple()
        z["choices"][...] = 1
        y = s.evaluate(z)
        np.testing.assert_allclose(y["accuracy"], 0.5)
        self.assertFalse(y["passed"].any())
        z["choices"][..., 1, 0] = -1
        with self.assertRaises(ValueError):
            s.evaluate(z)
