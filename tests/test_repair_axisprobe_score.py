import unittest

import numpy as np
import rtm_repair_axisprobe_score as s


class AxisResults(unittest.TestCase):
    def setUp(self):
        self.idx = np.array(list(np.ndindex(8, 2, 2, 2)))
        self.v = np.broadcast_to(1 - 2 * self.idx[:, 2], (2, 4, 13, 64)).copy()
        self.miss = s.prior.distribution(s.prior.Q)["miss"]
        self.v[:, 1] *= -1
        self.v[:, 2] = 0

    def test_half_corrupted(self):
        rate, trust = s.evaluate(self.v, self.idx, self.miss)
        self.assertEqual(trust.shape, (2, 2, 3, 3))
        np.testing.assert_allclose(trust[0, 1, 0], [0.95, 0.725, 0.05])
        np.testing.assert_allclose(rate[1, 1, 3], 0.5)

    def test_include_gate(self):
        rate, trust = s.evaluate(self.v, self.idx, self.miss)
        rate[..., 1:8, :] = 0.5
        rate[..., 10, :] = 0.5
        rate[..., 9, :] = 0.5
        trust[:, :, 2, :] = 0.8
        out = s.compare(rate, trust, self.idx[:, 0], np.ones(2, bool))
        np.testing.assert_array_equal(out["both"], [True, True, False])
        self.assertTrue(out["trustAccepted"].all())

    def test_ties(self):
        self.v[:, 0, 8, 0] = 0
        self.assertEqual(s.paired(self.v, self.idx)[0, 8], 31 / 32)
