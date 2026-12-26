import unittest

import numpy as np
import rtm_repair_memorevisebound_policy as p


class Bound(unittest.TestCase):
    def test_monotone(self):
        l, u = p.bounds()
        self.assertTrue((np.diff(u) <= 0).all())
        self.assertEqual(u[-1], 0)
        self.assertTrue((l <= u + 1e-12).all())
        x = p.policy()
        t = int(x["threshold"])
        self.assertLessEqual(u[t - 1], 0.01)
        self.assertGreater(l[t - 2], 0.01)

    def test_grid(self):
        law = p.order.law(12, np.array([0, 0.5, 1]))
        v = p.tails(law, law)
        np.testing.assert_array_equal(v[:, 2, 0], 0)
        np.testing.assert_array_equal(v[:-1, 0, 2], 1)
