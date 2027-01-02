import unittest
from fractions import Fraction as F
from math import comb

import numpy as np
import rtm_repair_historycap_policy as policy
import rtm_repair_historycap_verify as audit
from rtm_repair_losslimit_verify import changes


class HistoryCertificate(unittest.TestCase):
    def test_multipliers_are_exact_on_all_rows(self):
        for lo, hi in ((10, 14), (3, 7)):
            table, d = audit.multipliers(lo, hi)
            self.assertTrue(all(type(x) is int for x in table.flat))
            for i, k in np.ndindex(38, 38):
                count = sum(
                    comb(i, r) * comb(37 - i, k - r) * hi**r * lo ** (k - r)
                    for r in range(k + 1)
                )
                self.assertEqual(F(table[i, k], d), F(count, 20**k * comb(37, k)))

    def test_interior_matches_joint_enumeration(self):
        row = policy.report()[1]
        g, c, d = audit.enclosure(row)
        for x, y in ((0.123, 0.477), (0.55, 0.44), (0.87, 0.29)):

            def pmf(n, p):
                return np.array(
                    [comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(n + 1)]
                )

            a, b = 0.5 + 0.2 * x, 0.15 + 0.2 * y
            actual = changes((1 + np.array([a, b])) / 2, 20)[..., 1]
            mask = (np.arange(21)[:, None] - 10) * np.array([1, -1, -1, 1]) < 0
            flip = row["flip"][:, :, None] * mask
            law = pmf(16, (1 - a * b) / 2)
            reward = np.einsum("i,ijk,rjk->r", law, flip, actual)
            gain = pmf(37, x) @ np.asarray(g / d, float) @ pmf(37, y)
            loss = pmf(37, x) @ np.asarray(c / d, float) @ pmf(37, y)
            np.testing.assert_allclose(reward, [gain, -loss, gain], atol=1e-14, rtol=0)

    def test_corner_and_symmetry(self):
        row = policy.report()[1]
        g, c, d = audit.enclosure(row)
        self.assertEqual(F(c.max(), d), F(1, 100))
        self.assertEqual(g.min(), g[0, 0])
        self.assertEqual(c.max(), c[0, -1])
        row["num"][0, 1] = "0"
        with self.assertRaises(ValueError):
            audit.enclosure(row)

    def test_dual_gap_and_information_gain(self):
        r = audit.report()[1]
        self.assertLess(abs(float(r["gap"])), 1e-10)
        self.assertGreater(float(r["gainOverFresh"]), 0.00002)
        self.assertTrue(r["passed"])
