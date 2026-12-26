"""Timing, state isolation, capacity and joint adoption gates for discrepancy traces."""

import unittest

import numpy as np
import rtm_carry_online_current_trust_traces_score as score

fit = score.fit


class Lagged(unittest.TestCase):
    def test_explicit(self):
        d = np.array([0.5, -0.25, 0.0, 0.25])
        t = fit.traces(d, True)
        np.testing.assert_array_equal(t[0], [0.5, 0.0, 0.0, 0.0, 0.5, 0.0])
        np.testing.assert_array_equal(t[1], [-0.25, 0.125, 0.125, -0.03125, 0.125, 1.0])
        np.testing.assert_array_equal(t[2], [0.0, 0.03125, 0.15625, 0.0, -0.15625, 0.0])
        np.testing.assert_array_equal(t[3, 1:3], [0.0234375, 0.1171875])

    def test_future(self):
        d = np.random.default_rng(2481).normal(size=(2, 3, 64))
        a = fit.traces(d, True)
        d[0, :, 27:] *= -1.0
        b = fit.traces(d, True)
        np.testing.assert_array_equal(a[1], b[1])
        np.testing.assert_array_equal(a[..., :27, :], b[..., :27, :])
        np.testing.assert_array_equal(a[..., 27, 1:3], b[..., 27, 1:3])

    def test_reset_and_delay(self):
        b = np.zeros((2, 64))
        zero = np.zeros(2)
        x, f, _ = score.train.features(b, b + 1, np.array([2, 5]), zero, zero)
        a, c = [fit.features(x, f - b, v) for v in (True, False)]
        self.assertEqual(a.shape, c.shape)
        np.testing.assert_array_equal(c[..., [9, 10, 11, 13]], 0)
        for i, due in enumerate([4, 7]):
            np.testing.assert_array_equal(a[i, :due, 8:], 0.0)
            np.testing.assert_array_equal(a[i, due, 9:11], 0.0)
            np.testing.assert_array_equal(a[i, due + 1, 9:11], 0.25)

    def test_decision(self):
        rows = {i: {"lower": 0.001} for i in range(32)}
        profiles = {
            j: {"protected": {k: {"mean": 0.0} for k in score.score.PROTECT}}
            for j in range(2)
        }
        self.assertTrue(score.decide(rows, profiles))
        for v in (None, 0.0, -0.1):
            rows[23]["lower"] = v
            self.assertFalse(score.decide(rows, profiles))
        rows[23]["lower"] = 0.1
        profiles[1]["protected"]["novel"]["mean"] = -1e-10
        self.assertFalse(score.decide(rows, profiles))


if __name__ == "__main__":
    unittest.main()
