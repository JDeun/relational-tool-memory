"""R1872. Check binary schedules by full enumeration on short histories."""

import unittest
from itertools import product

import numpy as np
import rtm_carry_probe_interval_bound as trial


class IntervalChecks(unittest.TestCase):
    def test_binary_schedules(self):
        rng = np.random.default_rng(187201)
        for n in range(1, 9):
            p, q = rng.random((2, n))
            d = q - p
            t = rng.integers(0, 2, n) - p
            r = trial.segment(d, t)
            options = [
                (np.array(a), np.dot(a, d * (2 * t - d)))
                for a in product((0, 1), repeat=n)
            ]
            self.assertAlmostEqual(
                r[0], max(v for a, v in options if a.min() == a.max())
            )
            self.assertAlmostEqual(
                r[2], max(v for a, v in options if np.all(np.diff(a) >= 0))
            )
            self.assertAlmostEqual(
                r[4],
                max(v for a, v in options if abs(np.diff(np.r_[0, a, 0])).sum() <= 2),
            )
            self.assertAlmostEqual(r[5], max(v for _, v in options))

    def test_partial_optimum(self):
        d = np.array([1.0, 1.0])
        t = np.array([1.0, 0.0])
        np.testing.assert_allclose(
            trial.segment(d, t), [0.0, 0.5, 0.0, 0.5, 1.0, 1.0], atol=1e-12
        )
        np.testing.assert_array_equal(trial.segment(d * 0, t), np.zeros(6))
