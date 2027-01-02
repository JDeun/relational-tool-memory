import unittest

import numpy as np
from rtm_repair_memotopic_score import evaluate


def example():
    target = np.tile([0, 6], (512, 1))
    d = {"target": target, "allowed": np.ones((512, 2, 8), bool)}
    acts = np.tile([0, 5], (2, 256, 17, 1))
    acts[:, :, [0, 7], 1] = 6
    return d, {"pred": acts[:, :, :8], "direct": acts[:, :, 8:]}


class TestTopicScore(unittest.TestCase):
    def test_complete(self):
        d, y = example()
        y["pred"][1, 4, 0, 1] = 5
        z = evaluate(d, y)
        np.testing.assert_array_equal(z["rate"][:, 0], [1, 31 / 32])
        np.testing.assert_array_equal(z["byLanguage"][1, :, 0], [15 / 16, 1])
        np.testing.assert_array_equal(z["internal"], [True, False])
        np.testing.assert_array_equal(z["interval"][0], 1)
        self.assertEqual(z["approval"].min(), 1)

    def test_gates(self):
        d, y = example()
        y["pred"][0, :, 4, 1] = 6
        y["direct"][1, :, 7, 1] = 6
        z = evaluate(d, y)
        self.assertTrue(z["pass"].all())
        np.testing.assert_array_equal(z["both"], [False, True])
        self.assertFalse(z["internal"].any())
        self.assertEqual(z["delta"][1, 1], 0)
        np.testing.assert_array_equal(z["flip"], 128)

    def test_invalid(self):
        d, y = example()
        y["pred"][0, 0, 0, 1] = 0
        with self.assertRaises(ValueError):
            evaluate(d, y)
