"""Check delayed groups, exact optima and contrasting objectives on small problems."""

import unittest

import numpy as np
import rtm_carry_online_current_trust_range as study


class Range(unittest.TestCase):
    def test_partition(self):
        z = np.array([[0.1, 0.5, 1.0, 0.5]])
        active = np.array([[False, True, True, True]])
        f = np.array([[0.1, 0.5, 0.1, 0.75]])
        b = np.array([[0.1, 0.7, 0.8, 0.6]])
        g = study.partitions(z, z, z, np.ones(1, int), np.array([2]), active, b, f)
        np.testing.assert_array_equal(g["recovery"], [[0, 5, 9, 5]])
        np.testing.assert_array_equal(g["response"], [[0, 11, 19, 11]])
        np.testing.assert_array_equal(g["cause"], [[0, 22, 38, 22]])
        np.testing.assert_array_equal(g["disagree"], [[0, 44, 77, 44]])
        np.testing.assert_array_equal(g["slot"], [[0, 178, 310, 178]])
        f[0, 0] = 0.4
        with self.assertRaises(AssertionError):
            study.partitions(z, z, z, np.ones(1, int), np.array([2]), active, b, f)

    def test_optima(self):
        key = np.array([0, 0, 1, 2, 3])
        b = np.array([0.0, 0.0, 0.1, 0.5, 0.2])
        d = np.array([1.0, 1.0, 0.2, 0.3, 0.0])
        y = np.array([1.0, 0.0, 1.0, 0.0, 1.0])
        w = np.array([0.1, 0.3, 0.2, 0.2, 0.2])
        parts = study.moments(key, 4, b, d, y, w)
        r = study.solve(np.stack([parts] * 4), np.ones(4), study.prior.objectives())
        np.testing.assert_allclose(r["alpha"], [0.25, 1.0, 0.0, 1.0])
        self.assertAlmostEqual(r["upper"], r["lower"])
        self.assertEqual(r["verdict"], "possible")

    def test_refinement(self):
        # One shared fraction cannot fit opposite responses in two cells.
        p = np.array([[0.0, 0.5], [0.0, 0.5], [0.5, 0.5]])
        fine = np.stack([p] * 4)
        coarse = fine.sum(-1, keepdims=True)
        axes = study.prior.objectives()
        a, b = [study.solve(x, np.ones(4), axes) for x in (coarse, fine)]
        self.assertAlmostEqual(a["upper"], 0.75)
        self.assertAlmostEqual(b["upper"], 1.0)
        self.assertGreater(b["upper"], a["upper"])

    def test_conflict(self):
        zero = np.array([[0.0], [0.0], [1.0]])
        one = np.ones((3, 1))
        p = np.stack([zero, one, zero, one])
        for t, tag in [(0.0, "excluded"), (0.25, "open"), (0.3, "possible")]:
            r = study.solve(p, np.full(4, t), study.prior.objectives())
            self.assertAlmostEqual(r["upper"], t - 0.25)
            self.assertAlmostEqual(r["lower"], t - 0.25)
            self.assertEqual(r["verdict"], tag)


if __name__ == "__main__":
    unittest.main()
