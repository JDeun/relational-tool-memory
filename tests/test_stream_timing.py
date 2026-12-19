import unittest

import numpy as np
import rtm_carry_online_budget_stream_timing as study


class TestTiming(unittest.TestCase):
    def test_covariance(self):
        x = np.array([0.2, -0.6, 0.4, 0.9])
        y = np.array([0.1, -0.1, 0.5, 0.8])
        use = np.array([True, False, False, False])
        actual = np.where(use, x, y)
        reverse = np.where(use, y, x)
        (matched, timing), _ = study.isolate(
            use.mean(), actual.mean(), reverse.mean(), x.mean(), y.mean()
        )
        self.assertAlmostEqual(timing, np.mean((use - use.mean()) * (x - y)))
        self.assertAlmostEqual(matched + timing, actual.mean())
        with self.assertRaises(AssertionError):
            study.isolate(0.25, actual.mean(), 0.0, x.mean(), y.mean())
