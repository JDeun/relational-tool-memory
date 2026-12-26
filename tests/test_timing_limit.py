import unittest

import numpy as np
from rtm_carry_online_budget_timing_limit import certify


class TestTimingLimit(unittest.TestCase):
    def test_interior(self):
        g = np.array(
            [[0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0], [1.0, 0.0, 0.0, -1.0]]
        )
        ans = certify(g)
        np.testing.assert_allclose(ans["rates"], [1 / 3, 1 / 3])
        np.testing.assert_allclose(ans["weights"], np.ones(3) / 3)
        self.assertAlmostEqual(ans["lower"], 1 / 3)
        self.assertAlmostEqual(ans["upper"], 1 / 3)

    def test_faces(self):
        for row, value in (
            ([1.0, 1.0, 1.0, 1.0], 1.0),
            ([-3.0, -2.0, -2.0, -1.0], -1.0),
            ([0.0] * 4, 0.0),
        ):
            ans = certify(np.array([row]))
            self.assertEqual(ans["lower"], value)
            self.assertEqual(ans["upper"], value)
        with self.assertRaises(ValueError):
            certify(np.array([[0.0, 0.0, 0.0, 1.0]]))

    def test_random_certificates(self):
        rng = np.random.default_rng(5345)
        for n in [1, 2, 6, 19]:
            u, e, l = rng.normal(size=(3, n))
            g = np.stack([u, e, l, e + l - u], 1)
            ans = certify(g)
            x, y = ans["rates"]
            v = np.asarray(ans["weights"])
            self.assertTrue((v >= 0).all())
            self.assertAlmostEqual(v.sum(), 1.0)
            self.assertAlmostEqual((u + x * (e - u) + y * (l - u)).min(), (v @ g).max())
