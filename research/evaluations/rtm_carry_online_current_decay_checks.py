"""Regression tests for the arrival clock and selective attenuation."""

import unittest

import numpy as np
import rtm_carry_online_current_decay_score as score


class Decay(unittest.TestCase):
    def test_arrival(self):
        base = np.full((1, 4, 64), 0.2)
        p = np.broadcast_to(base, (2, 1, 4, 64)).copy()
        p[:, :, :2, 4:] = 0.8
        start = np.tile([2, 2, 63, 64], (2, 1, 1))
        choices = np.tile([0, 0, 0, -1], (2, 1, 1))
        flips = np.array([[0, 1, 1, 1]])
        q, lag, wrong = score.trial.interpolate(base, p, start, choices, flips)
        np.testing.assert_array_equal(wrong[0, 0], [False, True, True, False])
        np.testing.assert_array_equal(q[:, :, :, 2:], 0.2)
        np.testing.assert_array_equal(q[:, :, :, :2, :4], 0.2)
        np.testing.assert_array_equal(q[:, :, :, :2, 4], 0.8)
        self.assertEqual(lag[0, 0, 0, 12], 8)
        np.testing.assert_allclose(q[0, :, 0, 0, 12], [0.8, 0.5, 0.5, 0.8])
        np.testing.assert_allclose(q[0, :, 0, 1, 20], [0.8, 0.35, 0.8, 0.35])

    def test_boundary(self):
        d = {
            "overPersistent": {
                "returnedRule": {"bounds": [0, 0.01]},
                "all": {"bounds": [-2e-5, 0.01]},
            },
            "overNone": {k: {"mean": 0} for k in score.PROTECT},
        }
        self.assertEqual(
            score.gates(d), {"return": False, "overall": True, "protect": True}
        )
        d["overNone"]["novel"]["mean"] = -1e-8
        self.assertFalse(score.gates(d)["protect"])
