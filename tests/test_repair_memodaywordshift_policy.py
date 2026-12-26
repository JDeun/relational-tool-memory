import unittest

import numpy as np
from rtm_repair_memodaywordshift_policy import route
from rtm_repair_memodaywordshift_score import gates


class Response(unittest.TestCase):
    def test_absolute_endpoints_and_neutral(self):
        data = np.ones((10, 9, 16, 16))
        data[2] = data[7, 4] = -2
        data[5, 8] = 0
        data[6, 8] = 2
        hint = np.zeros((16, 16))
        hint[2] = 1
        ends = np.ones((2, 16, 16))
        ends[0, 1] = 0
        use, s = route({"scores": data, "margin": np.zeros_like(hint)}, hint, ends)
        self.assertEqual(use[0].sum(), 16)
        self.assertTrue(use[3].all())
        self.assertFalse(use[4].any())
        self.assertEqual(s[0, 8, 1, 0], 1)
        self.assertEqual(s[0, 8, 0, 0], -2)
        self.assertEqual(s[7, 8, 2, 0], 1)
        self.assertEqual(s[4, 8, 2, 0], -2)
        self.assertTrue((s[[0, 1, 2, 3, 4, 7, 8, 9], 4] == -2).all())
        ends[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            route({"scores": data, "margin": np.zeros_like(hint)}, hint, ends)

    def test_both_priors_and_shared_regime(self):
        gain = np.full((2, 3, 2, 10), 8.0)
        ci = np.ones((*gain.shape, 2))
        gain[0, 0, 1, 2] = -1.01
        ci[1, 0, 0, 4, 0] = 0
        passed, unique = gates(gain, ci, np.ones(2, bool), True)
        np.testing.assert_array_equal(passed, [False, True])
        self.assertFalse(unique.any())
        self.assertFalse(gates(gain, ci, np.ones(2, bool), False)[0].any())
