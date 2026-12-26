import unittest
from fractions import Fraction as F

import numpy as np
import rtm_repair_invert_actions as a
import rtm_repair_invert_detail as d
import rtm_repair_invert_policy as p


class OrientationTests(unittest.TestCase):
    def test_reversal(self):
        v = np.array([0.005, 0.4, 0.5, 0.6, 0.995])
        for n in p.PREFIX:
            for k in range(n + 1):
                self.assertEqual(p.posterior(n, n - k) + p.posterior(n, k), 1)
            self.assertEqual(p.posterior(n, n // 2), F(1, 2))
        result = p.decisions(v, np.array([0, 0.5, 1]))
        np.testing.assert_array_equal(result[:, 1], np.full(len(v), 2))
        np.testing.assert_array_equal(result[:, 0], result[::-1, 2])

    def test_visibility(self):
        z = a.execute([0, 1, 2])
        self.assertEqual(np.count_nonzero(z["seen"]), 12)
        self.assertTrue((z["probe"][:, :2] == -1).all())
        self.assertTrue((z["probe"][:, 2] >= 0).all())

    def test_worst_direction(self):
        x = np.zeros((3, 2, 2, 2, 2, 6, 4))
        x[0, 1, 1, 1, 0, 0, 2] = 0.141
        z = d.criteria(x.mean(2), x)
        self.assertFalse(z["success"][1, 1, 0])
        np.testing.assert_array_equal(z["gates"][0, 1, 1, 0], [True, True, False])
