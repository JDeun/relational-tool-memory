"""Verify the discrete interval ceiling against exhaustive feasible schedules."""

import itertools
import unittest

import numpy as np
import rtm_trust_intervals as study


class Intervals(unittest.TestCase):
    def test_brute(self):
        rng = np.random.default_rng(1263)
        for t in range(1, 10):
            delta = rng.normal(size=(11, t))
            delta[0] = 0
            found = study.frontier(delta)
            bits = np.array(list(itertools.product([0, 1], repeat=t)))
            starts = (np.diff(bits, prepend=0, axis=1) == 1).sum(1)
            counts = bits.sum(1)
            gains = delta @ bits.T
            for name, r in (("one", 1), ("two", 2), ("free", t)):
                for k in range(t + 1):
                    expected = gains[:, (starts <= r) & (counts <= k)].max(1)
                    np.testing.assert_allclose(
                        found[name][:, k], expected, atol=1e-12, rtol=0
                    )

    def test_spend(self):
        d = np.array([[2.0, -1.0, 3.0, -5.0, 4.0], [-2.0, -1.0, -3.0, -5.0, -4.0]])
        v = study.frontier(d)
        self.assertEqual(v["one"][0, 5], 4)
        self.assertEqual(v["two"][0, 5], 8)
        self.assertEqual(v["free"][0, 5], 9)
        self.assertFalse(v["free"][1].any())
