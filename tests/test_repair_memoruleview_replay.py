"""Synthetic state-by-state action decoding from independent score branches."""

import unittest

import numpy as np
from rtm_repair_memoruleview_replay import replay


def _fixture():
    rng = np.random.default_rng(321)
    state = np.array([rng.permutation(8) for _ in range(256)]).reshape(2, 128, 8)
    return np.zeros((2, 128, 2, 8, 8, 8)), state


class RuleViewReplayTest(unittest.TestCase):
    def test_all_candidates_and_arms_against_analytical_margins(self):
        scores, state = _fixture()
        rng = np.random.default_rng(865)
        idx = rng.integers(8, size=scores.shape[:-1])
        np.put_along_axis(scores, idx[..., None], np.log(9), axis=-1)
        # One candidate has nine times the weight of each other candidate.
        # The neutral background cancels, leaving a signed margin of 8/16.
        q, m, p = (2 * ((state >> bit) % 2) - 1 for bit in (2, 1, 0))
        axes = np.stack((q, m, p, m * p), axis=-1)[:, :, None]
        result = replay(scores, state)
        self.assertEqual(result.shape, (2, 128, 2, 8, 12))
        self.assertEqual(result.dtype, np.float64)
        for i, arm in enumerate((0, 1, 2, 4, 6, 7)):
            k = idx[..., arm]
            feature = np.take_along_axis(axes, (k // 2)[..., None], axis=-1)[..., 0]
            expected = (2 * (k % 2) - 1) * feature
            np.testing.assert_array_equal(result[..., 2 * i], expected)
            np.testing.assert_allclose(
                result[..., 2 * i + 1], expected / 2, atol=1e-15, rtol=0
            )

    def test_ties_and_small_soft_margins(self):
        scores, state = _fixture()
        q = 2 * (state // 4) - 1
        scores[..., 1, 1] = 2e-12
        scores[..., 2, 1] = 2e-11
        result = replay(scores, state)
        for branch in (0, 1):
            y = result[:, :, branch]
            np.testing.assert_array_equal(y[..., 0], -q)
            np.testing.assert_array_equal(y[..., 1], 0)
            np.testing.assert_array_equal(y[..., 2], q)
            np.testing.assert_array_equal(y[..., 3], 0)
            np.testing.assert_array_equal(y[..., 4], q)
            self.assertTrue((y[..., 5] * q > 1e-12).all())

    def test_displayed_states_and_replies_are_separate(self):
        scores, states = _fixture()
        scores = scores.astype(np.float32)
        expected = replay(scores, states)
        scores[..., [3, 5], :] = 2000
        scores[1, 72, 0, 5, 6, 1] = 3000
        expected[1, 72, 0, 5, 8:10] = 2 * (states[1, 72, 5] // 4) - 1
        with np.errstate(over="raise"):
            np.testing.assert_array_equal(replay(scores, states), expected, strict=True)

    def test_reject_invalid_input(self):
        scores, states = _fixture()
        with self.assertRaises(ValueError):
            replay(scores[..., :-1], states)
        with self.assertRaises(ValueError):
            replay(scores, states.astype(float))
        with self.assertRaises(ValueError):
            replay(scores, states + 1)
        scores[0, 0, 0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            replay(scores, states)
