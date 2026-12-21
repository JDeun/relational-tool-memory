import unittest

import numpy as np
import rtm_repair_keyfit_decision as d
import rtm_repair_keyfit_score as s


class Acceptance(unittest.TestCase):
    def setUp(self):
        self.path = np.full((2, 6, 48, 2, 2, 16), 0.65)
        self.path[:, 0] += 0.004
        self.pairs = np.arange(48).reshape(6, 2, 2, 2)
        self.mass = np.full((2, 48), 0.52)

    def test_every_gate(self):
        self.assertTrue(d.compare(self.path, self.mass, self.pairs)["screen"])
        self.mass[1] = 0.5
        a = d.compare(self.path, self.mass, self.pairs)
        np.testing.assert_array_equal(a["modelPass"], [True, False])
        self.path[0, 5] = 0.652
        self.assertFalse(d.compare(self.path, self.mass, self.pairs)["modelPass"][0])

    def test_reselect_best_each_time(self):
        delta = np.where(np.arange(48) % 4 < 2, 1, -1) * 0.05
        self.path[:, 1] += delta[:, None, None, None]
        self.path[:, 2] -= delta[:, None, None, None]
        out = d.compare(self.path, self.mass, self.pairs)
        self.assertTrue((out["advantage"] > 0.003).all())
        self.assertTrue((out["advantageInterval"][0] < 0).all())
        self.assertFalse(out["screen"])

    def test_membership(self):
        idx = np.tile(np.arange(4), (48, 1))
        weights = np.zeros((2, 48, 4))
        weights[:, :, 0] = 1
        m = s.matches(weights, idx, self.pairs, np.arange(48) % 2)
        np.testing.assert_array_equal(m[:, ::2], np.ones((2, 24)))
        np.testing.assert_array_equal(m[:, 1::2], np.zeros((2, 24)))
