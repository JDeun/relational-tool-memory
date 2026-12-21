import unittest

import numpy as np
import rtm_repair_exampleprobe_score as s


class QueryProbe(unittest.TestCase):
    def setUp(self):
        self.index = np.array(list(np.ndindex(8, 2, 2, 2)))
        self.truth = 1 - 2 * self.index[:, 2]
        self.role = np.zeros((2, 9, 64))
        self.role[:, 2] = self.truth
        self.action = np.zeros((2, 2, 2, 9, 64))
        self.action[0, 0] = self.role
        self.action[0, 1] = -self.role
        self.action[1, 0] = self.truth
        self.action[1, 1] = -self.truth

    def test_perfect_and_chance(self):
        r = s.evaluate(self.role, self.action, self.index)
        np.testing.assert_allclose(r[1, 0, :, :, 2, :], 0.95)
        np.testing.assert_allclose(r[:, 0, 1, :, 0, :], 0.59)
        np.testing.assert_allclose(r[:, 4, 1, :, 0, :], 0.41)
        np.testing.assert_allclose(r[:, 3, 1], r[:, 3, 0])
        np.testing.assert_allclose(
            r[:, :, :, :, 2, :][:, :, 1], r[:, :, :, :, 2, :][:, :, 0]
        )

    def test_thresholds(self):
        r = s.evaluate(self.role, self.action, self.index)
        stats = s.compare(r, self.index)
        self.assertTrue(stats["accepted"][:, 0].all())
        self.assertFalse(stats["accepted"][:, 1].any())
        self.assertFalse(stats["unique"].any())

    def test_invalid_prediction(self):
        self.role[0, 1, 2] = 0.7
        with self.assertRaises(ValueError):
            s.evaluate(self.role, self.action, self.index)
