import unittest

import numpy as np
import rtm_repair_memomasknumbound_score as s


class Ceiling(unittest.TestCase):
    def test_both_directions(self):
        x = np.zeros((2, 64, 2, 2, 2, 2, 2))
        x[0, 4, 0, 0, 0, 0, 0] = 2
        x[0, 4, 0, 0, 1, 0, 0] = 1
        x[0, 4, 0, 0, 1, 1, 0] = -1
        y = s.evaluate({"gap": x})
        self.assertEqual(y["ceiling"][0, 0, 0], 1 / 128)
        self.assertEqual(y["ceiling"][0, 2, 0], 1.5 / 128)
        self.assertEqual(y["floor"][0, 2, 0], 1)
        self.assertTrue(y["excluded"].all())

    def test_floor(self):
        x = np.zeros((2, 64, 2, 2, 2, 2, 2))
        x[:, :24:4, 0, 0, 0, 1, 0] = 2
        y = s.evaluate({"gap": x})
        self.assertEqual(y["floor"][1, 2, 0], 1 / 32)
        self.assertFalse(y["excluded"][0, 1, 0])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            s.evaluate({"gap": np.zeros(3)})
