import unittest

import numpy as np
import rtm_repair_memorenew_policy as p


class PosteriorTest(unittest.TestCase):
    def test_symmetry(self):
        x = p.rule(p.pmf())
        s = x["belief"]
        np.testing.assert_array_equal(s, -s.transpose(1, 0, 3, 2))
        np.testing.assert_array_equal(x["plan"][..., 0] > 0, abs(s) >= 0.25)
        self.assertTrue(0 < x["matched"] < 1)
        self.assertLess(abs(s).max(), 1)

    def test_tie(self):
        x = p.rule(p.pmf())
        self.assertEqual(x["plan"][0, 2, 1, 1, 2], 1)
        self.assertEqual(x["plan"][0, 2, 1, 0, 2], 2)
        self.assertEqual(x["belief"][1, 1, 0, 0], 0)
