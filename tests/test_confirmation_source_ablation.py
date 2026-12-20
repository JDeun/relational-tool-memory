import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_ablation as a


class AblationTest(unittest.TestCase):
    def test_strict_paired(self):
        s = np.zeros((3, 3, 4, 4, 64, 3, 3))
        s[..., 1:, :2] = 1
        s[..., 0, 2] = 2
        s[:, :, :, :, 3, 2, 0] = 0
        _m, c, w = a.compare(s)
        np.testing.assert_array_equal(np.asarray(c), np.tile([64, 63], (3, 3, 1)))
        self.assertEqual(w.shape, (3, 3, 64, 2))
        with self.assertRaises(ValueError):
            a.compare(s[..., 0])
