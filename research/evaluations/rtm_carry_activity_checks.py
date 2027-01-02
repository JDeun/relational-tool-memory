"""Current activity excludes all completed intervals and all future events."""

import unittest

import numpy as np
import rtm_carry_activity as trial
import rtm_carry_state_checks as dense


class ActivityChecks(unittest.TestCase):
    def test_indexing(self):
        idle = np.array([[0.8, 0.2], [0.2, 0.3], [0.1, 0.1]])
        live = np.zeros((3, 2, 3, 3, 2))
        live[1, 0, 1, 1] = [0.2, 0.3]
        live[2, 0, 1, 1] = [0.3, 0.2]
        live[2, 1, 1, 2] = [0.1, 0.2]
        parts = trial.indicator(idle, live)
        zero = trial.review.predict(*parts, np.zeros((1, 3, 2, 3)))
        np.testing.assert_allclose(zero, [[0, 0.5, 0.3]], atol=1e-12, rtol=0)

    def test_future_and_support(self):
        *_, row, s = dense.inputs(5, 64)
        prior = trial.timed.timing.prior
        mix = prior.components()[0]
        hazards = prior.hazards(np.broadcast_to(mix, (len(s), 9)))
        z = trial.timed.ratios(mix)
        a = trial.evaluate(row, s, z, hazards)[0]
        alt = tuple(v.copy() for v in row)
        alt[-1][20:] *= 0.01
        s[:, 20:, 1] += 1
        q = trial.evaluate(alt, s, z, hazards)[0]
        np.testing.assert_array_equal(a[:, :, :20], q[:, :, :20])
        self.assertGreater(abs(a[:, :, 20:] - q[:, :, 20:]).max(), 1e-7)
        self.assertFalse(a[:, :, 0].any())
