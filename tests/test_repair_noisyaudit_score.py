import unittest

import numpy as np
import rtm_repair_noisyaudit_score as s


class PolicyScore(unittest.TestCase):
    def setUp(self):
        self.index = np.repeat(list(np.ndindex(8, 2, 2)), 4, axis=0)
        self.choice = np.zeros((2, 4, 2, 2, 8, 18, 128), np.int8)
        self.choice[:, :, :, :, 7, 0] = 1 - 2 * self.index[:, 2]
        self.state = np.zeros((4, 2, 2, 8, 16), int)
        self.state[:, :, 1] = 6

    def apply(self):
        return s.evaluate(
            self.choice,
            self.state,
            self.index,
            s.p.old.MIX,
            s.p.NOISE,
            np.array([True, True]),
        )

    def test_switched(self):
        self.choice[:, :, :, 1, 7, 0] *= -1
        a = self.apply()
        np.testing.assert_equal(a["mean"][0, :, 0, 7, 0], [1.0, 0.9, 0.8, 0.7, 0.5])
        np.testing.assert_equal(a["quality"][0, 2, 7], [0.8, 0.1, 0.1])
        self.assertTrue(a["both"].all())

    def test_control(self):
        self.choice[:, :, :, :, 2, 17] = self.choice[:, :, :, :, 7, 0]
        a = self.apply()
        self.assertFalse(a["both"][-1])
        self.assertTrue(a["both"][:-1].all())

    def test_pair_removal(self):
        self.choice[..., 16:] = 0
        a = self.apply()
        self.assertFalse(a["both"].any())
        self.assertTrue((a["delta"] > 0).all())
