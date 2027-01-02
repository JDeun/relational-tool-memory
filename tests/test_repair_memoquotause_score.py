import unittest

import numpy as np
from rtm_repair_memoquotause_policy import report
from rtm_repair_memoquotause_score import evaluate


class Changes(unittest.TestCase):
    def test_optimum_and_no_change(self):
        x = report()[1]
        pred = np.tile(x["expected"][None, :, None, :], (2, 1, 10, 1))
        pred[:, :, 7] = pred[:, x["flip"], 0]
        pred[1, :, :] = [0, 8]
        table = x["expected"][:, None, :]
        y = {"pred": pred, "direct": table}
        z = evaluate(x, y)
        np.testing.assert_array_equal(z["pass"], [True, False])
        np.testing.assert_array_equal(z["changes"][0, 0], [[0, 0], [0, 0], [8, 8]])
        np.testing.assert_array_equal(z["counts"][:, 10, :], 4)
        pred[0, 3, 0, 1] = 3
        z = evaluate(x, y)
        self.assertFalse(z["pass"].any())
        self.assertEqual(z["aliases"][0, 0], 1)
        self.assertEqual(z["flips"][0], 1)
        self.assertEqual(z["counts"][0, 0, 2], 3)
