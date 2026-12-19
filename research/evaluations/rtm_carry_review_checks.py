"""Cross-check time- and cause-dependent review against causal replay."""

import unittest

import numpy as np
import rtm_carry_review as study
import rtm_carry_state_checks as dense


class ReviewChecks(unittest.TestCase):
    def test_replay(self):
        *_, row, s = dense.inputs(7, 16)
        none, paths, p = study.spans(row)
        n = p.shape[0]
        values, _ = study.policy(p, s)
        t = np.arange(n)
        lag = t[:, None] - t
        diff = (s[..., 1:] - s[..., :1]).transpose(0, 2, 1)[:, None, None]
        masks = np.stack([lag < 0, lag >= 0, lag == 0, (lag >= 0) & (lag < 4)])
        known = diff * (masks[None, :, :, None, :] & (lag >= 0)[:, None, :])
        random = (
            np.random.default_rng(1580).normal(size=values.shape)
            * (lag >= 0)[:, None, :]
        )
        all_values = np.concatenate([values, known, random], 1)
        predictions = study.predict(none, paths, all_values)
        for j in range(n):
            scores = all_values[:, :, j].reshape(-1, 2, n).transpose(0, 2, 1)
            scores = np.pad(scores, ((0, 0), (0, 0), (1, 0)))
            ref = dense.state.kernel(row, scores)[2][:, j, :, 1].sum(-1)
            np.testing.assert_allclose(
                ref, predictions[:, :, j].ravel(), atol=1e-12, rtol=0
            )

    def test_direction_and_revival(self):
        p = np.zeros((4, 2, 4))
        p[:, :, 0] = [[0.2, 0.2], [0.3, 0.1], [0.1, 0.3], [0.3, 0.1]]
        s = np.ones((1, 4, 3))
        s[:, :, 0] = 0
        _, mask = study.policy(p, s)
        np.testing.assert_array_equal(
            mask[0, :, :, 0], [[0, 0], [1, 0], [0, 1], [1, 0]]
        )
        _, rev = study.policy(p, -s)
        np.testing.assert_array_equal(rev[0, :, :, 0], [[0, 0], [0, 1], [1, 0], [0, 1]])

    def test_future(self):
        *_, row, s = dense.inputs(5, 16)
        x, k, _ = study.evaluate(row, s)
        alt = tuple(a.copy() for a in row)
        alt[-1][10:] *= 0.25
        s[:, 10:, 1] += 1
        y, j, _ = study.evaluate(alt, s)
        np.testing.assert_array_equal(k[:, :10], j[:, :10])
        np.testing.assert_array_equal(x[:, :, :10], y[:, :, :10])
        self.assertGreater(abs(x[:, :, 10:] - y[:, :, 10:]).max(), 1e-7)
