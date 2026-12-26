"""Enumerate repair locations and times independently from the suffix algorithm."""

import unittest

import numpy as np
import rtm_age_confirm_limit as limit


class SignedAuditTests(unittest.TestCase):
    def test_timing_ceiling(self):
        rng = np.random.default_rng(107901)
        for n in (4, 6, 12, 64):
            x = rng.normal(size=(12, 4, n))
            x[0] = -1
            times = np.stack([np.sort(rng.choice(n, 4, replace=False)) for _ in x])
            actual = limit.best(x, times)
            for i, seq in enumerate(x):
                alternatives = {"arrival": [], "fourth": [], "any": []}
                for slot, values in enumerate(seq):
                    for t in range(times[i, slot], n):
                        gain = sum(values[t:]) / n
                        if t == times[i, slot]:
                            alternatives["arrival"].append(gain)
                        if t == times[i, -1]:
                            alternatives["fourth"].append(gain)
                        alternatives["any"].append(gain)
                for key, v in alternatives.items():
                    self.assertAlmostEqual(actual[key][i], max([0] + v))

    def test_expected_gain(self):
        ref = np.full((1, 6), 1.0)
        fixed = np.zeros((1, 4, 6))
        t = np.arange(1, 5)[None, :]
        expected = limit.study.gain_matrix(ref, fixed, np.full((1, 4), 0.25), t)
        np.testing.assert_array_equal(expected, [[0, 0.25, 0.5, 0.75, 1, 1]])
        fixed[:, 2, :] = 1.0
        first = np.array([[0.0, 0.0, 1.0, 0.0]])
        np.testing.assert_array_equal(limit.study.gain_matrix(ref, fixed, first, t), 0)

    def test_no_signal(self):
        times = np.array([[1, 2, 3, 7]])
        delta = np.zeros((1, 4, 8))
        delta[:, 0, 0] = 10
        for v in limit.best(delta, times).values():
            np.testing.assert_array_equal(v, 0.0)
