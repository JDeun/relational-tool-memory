"""Verify binary endpoints against an exhaustive coefficient grid."""

import unittest

import numpy as np
import rtm_carry_online_current_direction_score as score


class Direction(unittest.TestCase):
    def test_grid(self):
        q = np.array([0.1, 0.25, 0.75, 0.85, 0.4])
        d = np.array([-0.8, 0.2, -0.15, 0.6, 0.1])
        y = np.array([0.0, 0.0, 1.0, 1.0, 1.0])
        s = np.array(
            [
                [0, -0.5, 0.6, 0.3, -0.2],
                [0.5, -0.1, 0.8, -0.9, 0.9],
                [1.0] * 5,
                [-1.0] * 5,
            ]
        )
        sign, ends = score.trial.endpoint(q, d, s)
        actual = np.clip(q + s[:2] * d, 0, 1)
        persistent, full, fixed, free, realized = score.envelope(q, ends, actual, y)
        grid = np.linspace(0, 1, 1001)[:, None, None]
        loss = (np.clip(q + grid * sign * d, 0, 1) - y) ** 2
        np.testing.assert_allclose(fixed, loss.min(0))
        np.testing.assert_allclose(free, loss.min((0, 1)))
        self.assertEqual(fixed[0, 0], persistent[0])
        self.assertEqual(full[0, 0], persistent[0])
        self.assertTrue((realized >= fixed[:2]).all())

    def test_weighting_before_min_is_wrong(self):
        q = np.full((384, 9, 64), 0.5)
        y = np.zeros((384, 1, 64))
        pos = q.copy()
        pos[:, 0] = 0.4
        pos[:, 1:] = 0.9
        ends = np.stack([pos, 1 - pos])
        persistent, full, fixed, _, _ = score.envelope(q, ends, ends, y)
        self.assertTrue(
            (
                score.aggregate(fixed)
                < np.minimum(score.aggregate(persistent), score.aggregate(full))
            ).all()
        )

    def test_nonbinary(self):
        with self.assertRaises(AssertionError):
            score.envelope(0.5, np.array([0.1, 0.9]), np.array([0.4]), 0.4)
