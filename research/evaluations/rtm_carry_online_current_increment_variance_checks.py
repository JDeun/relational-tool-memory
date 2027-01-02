"""R3092. Known-sign and variance checks for the five-fit decomposition."""

import unittest

import numpy as np
import rtm_carry_online_current_increment_variance as v


class Check(unittest.TestCase):
    def test_correct_weighting(self):
        p = np.zeros((5, 2, 2, 9, 2))
        p[:, 0, 0, 0, 0] = [0, 0, 0, 1, 1]
        p[:, 1, 0, :, 0] = 0.3
        p[:, :, 1] = 1
        mask = np.array([[True, False], [False, False]])
        y = np.zeros((2, 2))
        metrics = v.losses(p, p.mean(0), y, mask)
        row = v.decompose(*metrics, 0, 1, 0.01)
        self.assertAlmostEqual(row["varianceInternal"], 0.12)
        self.assertAlmostEqual(row["varianceControl"], 0)
        self.assertAlmostEqual(row["mean"], -0.11)
        self.assertAlmostEqual(row["averagingGain"], 0.12)
        self.assertAlmostEqual(row["published"], 0.01)
        self.assertEqual(v.counts([row] * 32)["flips"], 32)
        self.assertEqual(v.counts([row] * 32)["bothSigns"], 32)
        with self.assertRaises(AssertionError):
            v.decompose(*metrics, 0, 1, -0.01)

    def test_constant(self):
        g = np.tile([0.125, 0.25], (5, 1))
        row = v.decompose(g, g.mean(0), g.var(0), 0, 1, 0.125)
        self.assertEqual(v.counts([row] * 32)["allFive"], 32)
        self.assertEqual(v.counts([row] * 32)["flips"], 0)


if __name__ == "__main__":
    unittest.main()
