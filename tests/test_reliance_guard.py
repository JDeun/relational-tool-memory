import unittest

import numpy as np
import rtm_reliance_guard_score as score

guard = score.guard


class GuardTest(unittest.TestCase):
    def test_ties_and_intersection(self):
        # 2x-2x² and x-.5x² intersect at 2/3 with opposite slopes.
        a = np.array([[2.0, 0, 2, 1], [1.0, 0, 2, -1]])
        b = np.array([[2.0, 0, 1, 0], [0.5, 0, 1, 0]])
        strength, gain = guard.optimize(a, b)
        np.testing.assert_allclose(strength, [2 / 3, 0, 1, 0])
        np.testing.assert_allclose(gain, [4 / 9, 0, 1, 0])
        with self.assertRaises(ValueError):
            guard.optimize(a, -b)

    def test_nearest_flip_and_brier_bound(self):
        q, ends = guard.chances()
        np.testing.assert_allclose(q, 0.875 * ends[0] + 0.125 * ends[1])
        np.testing.assert_allclose(
            guard.nearest(np.array([[0.1, 0.9, 0.4], [0.35, 0.7, 0.9]])),
            [0.35, 0.7, 0.5],
        )
        z = np.random.default_rng(7).normal(size=(24, 6))
        base, p, c = guard.policy.split(z, np.zeros((24, 4, 2, 6)))
        v = guard.one((z, base, p, c, c), 0.3)
        np.testing.assert_allclose(
            v["strength"][0][v["mask"][0]], 1, atol=1e-12, rtol=0
        )
        self.assertTrue((v["gain"][0] >= v["gain"][1] - 1e-12).all())

    def test_worst_endpoint_and_skip(self):
        toy = np.zeros((2, 4, 2, 5, 2, 24))
        toy[:, :, :, 1:, 1] = 0.1
        v = score.comparisons(toy)
        np.testing.assert_array_equal(v["screen"], True)
        np.testing.assert_array_equal(v["joint"], False)
        np.testing.assert_allclose(v["delta"][..., 1:], 0.1)
        roots = guard.prior.crossing(np.array([[0.2, 0.2], [0.1, -0.3], [0.6, 0.2]]))
        np.testing.assert_allclose(roots, [-1, 0.25, -1])
