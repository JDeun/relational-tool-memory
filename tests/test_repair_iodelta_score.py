import unittest

import numpy as np
import rtm_repair_iodelta_score as s


class Results(unittest.TestCase):
    def setUp(self):
        self.idx = np.array(list(np.ndindex(8, 2, 2, 2)))
        self.x = np.broadcast_to(1 - 2 * self.idx[:, 2], (2, 2, 10, 64)).copy()
        self.x[:, 1] *= -1

    def test_strict(self):
        self.x[:, :, 3] = 1
        self.x[0, 0, 0, 4] = 0
        perm = np.random.default_rng(7070).permutation(64)
        success = s.paired(self.x[..., perm], self.idx[perm])
        self.assertEqual(success[0, 0], 31 / 32)
        self.assertEqual(success[0, 3], 0)
        self.assertEqual(success[1, 0], 1)

    def test_corruption(self):
        miss = s.prior.distribution(s.prior.Q)["miss"]
        rates = s.rates(self.x, self.idx, miss)
        np.testing.assert_allclose(rates[1, 1, :, 0, 8, 20], 0.95 - 0.9 * s.CORRUPTION)
        np.testing.assert_allclose(rates[:, 4], 0.5)

    def test_omissions(self):
        rate = np.full((5, 5, 5, 2, 10, 64), 0.5)
        rate[..., 8, :] = 0.9
        rate[..., 0, :8] = 1
        out = s.compare(rate, self.idx[:, 0], np.array([True, False]))
        self.assertTrue(out["accepted"][0, :2].all())
        self.assertFalse(out["accepted"][0, 2])
        self.assertFalse(out["both"].any())
