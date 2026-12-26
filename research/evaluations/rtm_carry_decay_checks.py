"""Time boundaries and label invariance of causal decay."""

import unittest

import numpy as np
import rtm_carry_decay as study


class DecayChecks(unittest.TestCase):
    def test_zero_one_and_lag(self):
        d = np.array([0.0, 0.5, 1.0, 0.0])
        change, fixed, lag, full, current = study.retention(d, 0.5)
        np.testing.assert_array_equal(full, np.tri(4))
        np.testing.assert_array_equal(current, np.eye(4))
        np.testing.assert_array_equal(change[1], [0.5, 1, 0, 0])
        np.testing.assert_array_equal(change[3], [0, 0, 1, 1])
        np.testing.assert_array_equal(lag[3], [0, 0, 0, 1])
        np.testing.assert_array_equal(fixed[3], [0.125, 0.25, 0.5, 1])
        altered = study.retention(np.zeros(4), 0.5)
        np.testing.assert_array_equal(altered[2, :2], lag[:2])

    def test_causal(self):
        rng = np.random.default_rng(1607)
        before, after = rng.dirichlet(np.ones(6), (2, 64)).reshape(2, 64, 3, 2)

        def run(x, y):
            return study.variation([{"before": x, "x": y}])[0]

        d = run(before, after)
        np.testing.assert_array_equal(d, run(before[..., ::-1], after))
        altered = after.copy()
        altered[31:] = before[31:]
        a = study.retention(d, 0.1)
        b = study.retention(run(before, altered), 0.1)
        np.testing.assert_array_equal(a[:, :31], b[:, :31])
        self.assertTrue((a[0, 31] != b[0, 31]).any())
