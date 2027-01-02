import unittest

import numpy as np
from rtm_repair_oneaudit_score import evaluate, p


class OneCall(unittest.TestCase):
    def setUp(self):
        self.index = np.repeat(list(np.ndindex(8, 2, 2)), 4, axis=0)
        self.choice = np.zeros((2, 4, 2, 6, 13, 128), np.int8)
        self.choice[:, :, :, 5, 0] = 1 - 2 * self.index[:, 2]

    def score(self):
        return evaluate(self.choice, self.index, p.MIX, np.ones(2, bool))

    def test_mixture(self):
        self.choice[:, 1, :, 5, 0] *= -1
        a = self.score()
        np.testing.assert_allclose(a["mean"][:, 0, 5, 0], [0.9, 1, 1, 0.7, 1])
        self.assertTrue(a["both"].all())

    def test_exclusion(self):
        self.choice[:, :, :, 5, 0, 16:] = 0
        a = self.score()
        self.assertGreater(a["delta"][0, 0, 0], 0.01)
        self.assertFalse(a["both"].any())

    def test_cross_policy(self):
        self.choice[:, :, :, 2, 10] = self.choice[:, :, :, 5, 0]
        a = self.score()
        self.assertFalse(a["both"][-1])
        self.assertTrue(a["both"][:-1].all())
