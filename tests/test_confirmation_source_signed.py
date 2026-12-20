import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_signed as s


class SignedTest(unittest.TestCase):
    def test_gates(self):
        scores = np.ones((2, 3, 10, 3))
        scores[..., 0, :2] = 0.0
        scores[..., 0, 2] = 1.0
        scores[..., 8, 1] = 0.0
        c = np.ones((2, 3, 8, 3))
        f, w = s.decisions(scores, c, c)
        self.assertEqual(f.shape, (2, 3, 6))
        self.assertFalse(f[..., 3].any())
        self.assertTrue(f[..., 2].all())
        self.assertFalse(w[..., -1].any())
        scores[..., 8, 1] = 1e-8
        scores[..., 7, 2] = 0.0
        self.assertTrue(s.decisions(scores, c, c)[0].all())
        scores[..., 9, 0] = 0.00009
        f, _ = s.decisions(scores, c, c)
        self.assertFalse(f[..., 2:4].any())

    def test_policy(self):
        p = np.full((8, 2673), 0.25)
        index = np.tile([-16, 16, 0, -8, 8, 2, 3, 4], (64, 1))
        res = s.policy(p, index, np.full((64, 2673), 0.3))
        np.testing.assert_array_equal(res[3, :5, 0], [0.75, 0.25, 0.5, 0.625, 0.375])
        np.testing.assert_array_equal(res[:, 8], 0.3)
        np.testing.assert_array_equal(res[:, 9], 0.5)
        index[0, 0] = 17
        with self.assertRaises(ValueError):
            s.policy(p, index, res[:, 8])
