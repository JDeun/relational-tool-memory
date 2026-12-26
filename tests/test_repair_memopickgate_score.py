import unittest

import numpy as np
from rtm_repair_memopickgate_score import evaluate


class TestPairs(unittest.TestCase):
    def test_different(self):
        a = np.zeros((64, 4, 3))
        i = np.arange(64)
        a[i, i % 2 + 1, 1] = 1
        gate = np.full((2, 64, 2, 2, 2, 3), 1 / 3)
        gate[:, i, i % 2] = [0, 1, 0]
        v = np.zeros((2, 64, 2, 2, 2, 11))
        for t in range(2):
            v[:, i, i % 2, t, t, 0] = 1 - 2 * t
        x = evaluate({"runs": a}, {"vote": v}, {"gate": gate, "extra": v[..., -2:]})
        np.testing.assert_array_equal(x["moved"] & x["keep"], True)
        np.testing.assert_array_equal(x["gain"], 0.5)

    def test_same(self):
        with self.assertRaises(AssertionError):
            evaluate({"runs": np.zeros((64, 4, 3))}, {}, {})
