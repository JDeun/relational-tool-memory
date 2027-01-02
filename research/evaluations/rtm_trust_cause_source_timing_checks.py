"""Check path and time restrictions against explicit loops."""

import unittest

import numpy as np
import rtm_trust_cause_source_timing as timing


class Timing(unittest.TestCase):
    def test_timing(self):
        rng = np.random.default_rng(1758)
        x = rng.random((7, 3, 16))
        row = np.array([1, 1, 1, 3, 7, 7, 7])
        mass = np.array([0.1, 0.2, 0.7])
        ids, totals, scores = timing.reduce_segment(row, mass, x)
        expected = 0
        segmented = 0
        for i, k in enumerate((1, 3, 7)):
            a = x[row == k].sum(0)
            np.testing.assert_allclose(totals[i], mass @ a)
            expected += min(mass @ a)
            segmented += sum(m * min(v) for m, v in zip(mass, a, strict=True))
        np.testing.assert_array_equal(ids, [1, 3, 7])
        np.testing.assert_allclose(
            scores,
            [
                expected,
                sum(min(mass @ v) for v in x),
                segmented,
                sum(mass @ v.min(1) for v in x),
            ],
        )

    def test_clairvoyance(self):
        x = np.array([[[0.0, 1.0], [1.0, 0.0]], [[1.0, 0.0], [0.0, 1.0]]])
        _, _, g = timing.reduce_segment(np.zeros(2, int), np.array([0.25, 0.75]), x)
        np.testing.assert_allclose(g, [1, 0.5, 1, 0])
