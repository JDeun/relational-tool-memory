"""Verify endpoint masks, conditional score damping, and prefix consistency."""

import unittest

import numpy as np
import rtm_carry_corners as study
import rtm_carry_state_checks as dense


class CornerTests(unittest.TestCase):
    def test_all_subsets_and_continuous_controls(self):
        *_, row, s = dense.inputs(7, 16)
        dist = study.compress(row)
        p = study.corners(dist, s)
        rng = np.random.default_rng(1573)
        for t in (0, 2, 4, 7, 15):
            age = min(t + 1, 4)
            recent = s[:, t + 1 - age : t + 1]
            scores = np.zeros((len(s), 16, 16, 3))
            scores[:, :, t + 1 - age : t + 1] = (
                recent[:, None] * study.BITS[None, :, :age, None][:, :, ::-1]
            )
            u = rng.random((len(s), 24, age, 1))
            w = np.exp(recent - recent.max(-1, keepdims=True))
            soft = np.zeros((len(s), 24, 16, 3))
            soft[:, :, t + 1 - age : t + 1] = np.log(1 - u + u * w[:, None])
            packed = np.concatenate([scores, soft], axis=1).reshape(-1, 16, 3)
            pred = (
                dense.state.kernel(row, packed)[2][:, t, :, 1]
                .sum(-1)
                .reshape(len(s), -1)
            )
            np.testing.assert_allclose(p[:, t], pred[:, :16], rtol=0, atol=1e-12)
            self.assertTrue(
                (pred[:, 16:] >= p[:, t].min(-1, keepdims=True) - 1e-12).all()
            )
            self.assertTrue(
                (pred[:, 16:] <= p[:, t].max(-1, keepdims=True) + 1e-12).all()
            )

    def test_future_observations_and_scores(self):
        *_, row, s = dense.inputs(5, 16)
        baseline = study.corners(study.compress(row), s)
        alt = tuple(x.copy() for x in row)
        alt[-1][8:] *= 0.1
        s[:, 8:, 1] -= 3
        p = study.corners(study.compress(alt), s)
        np.testing.assert_array_equal(p[:, :8], baseline[:, :8])
        self.assertGreater(abs(p[:, 8:] - baseline[:, 8:]).max(), 1e-8)
