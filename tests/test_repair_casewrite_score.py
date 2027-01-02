import unittest

import numpy as np
import rtm_repair_casewrite_score as mod


class Mixtures(unittest.TestCase):
    def setUp(self):
        self.index = np.array(list(np.ndindex(8, 2, 2, 2)))
        self.choice = np.broadcast_to(1 - 2 * self.index[:, 2], (2, 2, 9, 64)).copy()
        self.choice[:, 1, 0] *= -1
        self.choice[:, :, 2:] = 0
        self.prev = mod.prior.distribution(mod.prior.Q)

    def rate(self):
        return mod.evaluate(
            self.choice, self.index, self.prev["joint"], self.prev["miss"]
        )

    def test_inversion_and_tie(self):
        r = self.rate()
        np.testing.assert_allclose(r[1, 2, :, 0, 0, 7], 1 - mod.CORRUPTION)
        np.testing.assert_allclose(r[..., 2:, :], 0.5)
        np.testing.assert_allclose(r[:, 4], 0.5)
        np.testing.assert_allclose(r[1, 1, 0, :, 0], 1 - self.prev["miss"][1, 1])

    def test_joint_check(self):
        self.prev["joint"][0, 0, 0, 0] = 0
        with self.assertRaises(AssertionError):
            self.rate()

    def test_restoration_and_best(self):
        r = self.rate()
        r[:, :, :, :, 7] = r[:, :, :, :, 0]
        d = mod.compare(r, self.index, np.array([True, False]))
        np.testing.assert_array_equal(d["accepted"], [[True, False], [False, False]])
        self.assertFalse(d["unique"])
        self.assertFalse(d["useful"])

    def test_one_group_dependency(self):
        r = self.rate()
        r[:, :, :, :, 0, 8:] = 0.5
        d = mod.compare(r, self.index, np.ones(2, bool))
        self.assertTrue((d["delta"] > 0.02).all())
        self.assertFalse(d["accepted"].any())
