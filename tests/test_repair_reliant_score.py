import unittest

import numpy as np
from rtm_repair_reliant_score import evaluate


class Score(unittest.TestCase):
    def setUp(self):
        self.index = np.repeat(list(np.ndindex(8, 2, 2)), 4, axis=0)
        self.c = np.zeros((2, 32, 128), np.int8)
        self.c[:, 5] = 1 - 2 * self.index[:, 2]
        self.passed = np.array([True, True])

    def run_score(self):
        d = np.tile(self.c[:, None, [5, 10, 11, 16, 17]], (1, 6, 1, 1))
        return evaluate(self.c, d, self.index, self.passed)

    def test_perfect(self):
        a = self.run_score()
        self.assertTrue(a["adopt"])
        self.assertFalse(a["both"][0])
        self.assertTrue((a["mean"][:, 0] == 0.5).all())
        self.assertTrue((a["gains"][:, 0] == 64).all())
        self.passed[1] = False
        self.assertFalse(self.run_score()["adopt"])

    def test_group_requirement(self):
        self.c[:, 16, :16] = self.c[:, 5, :16]
        a = self.run_score()
        self.assertGreater(a["delta"][0, 0], 0.02)
        self.assertFalse(a["both"][0])
        self.assertTrue(a["adopt"])

    def test_external(self):
        self.c[0, 30] = self.c[0, 5]
        a = self.run_score()
        self.assertTrue(a["both"][5])
        self.assertFalse(a["both"][6])
        self.assertFalse(a["adopt"])

    def test_unequal_controls(self):
        self.c[1, 16] = 1
        with self.assertRaises(ValueError):
            self.run_score()
