"""Endpoint, shared receipt and exact ranking checks for R6357–6363."""

import unittest
from fractions import Fraction

import numpy as np
from rtm_repair_dual_check import ranked
from rtm_repair_dual_exact import masses, strict
from rtm_repair_dual_reuse import threshold
from rtm_repair_dual_select import maximum, posterior, reward
from rtm_repair_dual_trust import choices, shrink


class SharedTest(unittest.TestCase):
    def test_ignore_and_full_noise(self):
        p = np.arange(1.0, 65.0)
        p /= p.sum()
        x = np.array([1.0, -0.8] * 32)
        original = shrink(x, p, 0.0)
        ignored = shrink(x, p, 0.5)
        np.testing.assert_allclose(x, original)
        np.testing.assert_array_equal(ignored[::2], ignored[1::2])
        self.assertAlmostEqual(ignored[0], -0.2)
        self.assertAlmostEqual(shrink(x, p, 0.25)[0], 0.28)
        rows = choices(x, p, 0.5)
        np.testing.assert_array_equal(rows[:, 1], rows[:, 2])
        np.testing.assert_array_equal(rows[0, 3], rows[1, 3])
        self.assertTrue((rows[0, 0] != rows[1, 0]).all())
        with self.assertRaises(ValueError):
            shrink(x, p, -0.1)

    def test_strictly_larger(self):
        gain = np.array([0.0, -0.2, 0.25, 1 / 217, 0.30001])
        np.testing.assert_array_equal(threshold(gain), [-1, -1, 5, 218, 4])
        self.assertEqual(strict(Fraction(1, 217)), 218)
        self.assertEqual(strict(Fraction(2, 5)), 3)
        self.assertEqual(strict(Fraction(-1, 4)), -1)

    def test_bayes_inversion(self):
        raw = masses()
        law = raw / raw.sum()
        alt = np.arange(64) ^ 1
        for q in (0.0, 0.1, 0.35, 0.45, 0.5):
            seen, prob, episode = posterior(law, q)
            np.testing.assert_allclose(prob.sum(0), 1)
            np.testing.assert_allclose(seen * prob[0] * episode, (1 - q) * law[:, 1])
            np.testing.assert_allclose(seen * prob[1] * episode[alt], q * law[alt, 1])

    def test_link_conflict(self):
        cases = np.array(list(np.ndindex(2, 2)))
        episode = np.array([0.0, 0.5, 1.0])
        p = np.ones((3, 2))
        x = np.zeros((3, 2, 4), bool)
        y = reward(x, p, episode, cases)
        np.testing.assert_allclose(y[:, 0, 0], 0.8275)
        np.testing.assert_allclose(y[:, 1, 3], 0.4)
        np.testing.assert_allclose(y[:, 0, 1], [0.4, 0.61375, 0.8275])
        np.testing.assert_allclose(y + reward(~x, p, episode, cases), 1.2275)

    def test_utility_of_ties(self):
        rng = np.random.default_rng(6362)
        for n in (4, 6, 192):
            sizes = np.array([1, 16, 64, 256])
            p = rng.integers(5, size=n)
            gain = rng.random(n)
            np.testing.assert_allclose(
                maximum(p, sizes) @ gain, ranked(p, gain, sizes), atol=1e-13, rtol=0
            )
