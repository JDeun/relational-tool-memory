"""Synthetic checks for paired record errors and held-panel gain selection."""

import unittest

import numpy as np
from rtm_repair_fiveway_counts import _choose, reduce_votes


class FivewayCounts(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7296)
        tickets = np.repeat(list(np.ndindex(8, 2, 2)), 4, axis=0)
        self.index = np.stack([rng.permutation(tickets) for _ in range(5)])
        self.truth = 1 - 2 * self.index[..., 2]
        self.mass = rng.dirichlet(np.ones(17), size=(5, 5))
        self.raw = np.zeros((5, 2, 4, 128, 85), np.int8)
        self.state = np.zeros((5, 17, 4, 2, 2, 2, 16), np.int8)
        self.calls = np.zeros_like(self.state)
        self.f = {"raw": self.raw, "state": self.state, "calls": self.calls}

    def score(self):
        return reduce_votes(self.index, self.f, self.mass)

    def test_credit_and_stats(self):
        self.raw[:, 1, :, :, 0] = -self.truth[:, None]
        self.raw[:, 0, 0, :, 1] = self.truth
        self.raw[:, 0, 0, :, 2] = self.truth
        self.raw[:, 0, 1:, :, 2] = -self.truth[:, None]
        self.raw[:, 0, :, :, 3] = -self.truth[:, None]
        self.raw[:, 0, :, :, 33] = self.truth[:, None]
        self.calls[:] = 1
        # Eleven is language one of operation five in the last panel.
        self.state[4, ..., 11] = 2
        self.calls[4, ..., 11] = 2
        result = self.score()
        want = np.full((3, 5, 8, 2, 6), 0.5)
        want[..., 1, 0] = 0
        want[..., 0, 1] = 1
        want[..., 0, 2] = 1
        want[..., 0, 3] = 1
        want[..., 0, 4] = 0
        want[..., 0, 5] = 1
        want[1, :, :, 0, 1] = 0.85
        want[1, :, :, 0, 2] = 0.7
        want[2, 4, 5, 0, 1:3] = [0.75, 0.5]
        np.testing.assert_allclose(result["group"], want, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(result["chosen"][..., 0], 29)
        np.testing.assert_array_equal(result["chosen"][..., 1], 0)
        np.testing.assert_allclose(result["stats"][:4], [[1, 0.3, 48]] * 4)
        np.testing.assert_allclose(result["stats"][4], [15 / 16, 0.3 + 0.6 / 16, 49])

    def test_no_held_panel_leakage(self):
        # Gains 1 and 2 tie in training without panel 4. The held panel alone
        # strongly prefers gain 2. Each condition must pick its own winner.
        self.raw[4, 0, :, :, 6] = self.truth[4]
        self.raw[4, 0, :, :, 5] = -self.truth[4]
        self.raw[:4, 0, :, :, 5:7] = self.truth[:4, None, :, None]
        self.raw[:, 1, 0, :, 84] = self.truth
        self.raw[:, 1, 2, :, 13] = self.truth
        self.state[:] = 2
        result = self.score()
        expected = np.full((3, 5, 2), 2)
        expected[:, 4, 0] = 1
        expected[:2, :, 1] = 80
        expected[2, :, 1] = 9
        np.testing.assert_array_equal(result["chosen"], expected)
        np.testing.assert_allclose(result["group"][:, 4, :, 0, 5], 0)

    def test_calibration_and_unchanged_state(self):
        self.mass[0] = np.eye(5, 17)
        self.state[:] = np.arange(4)[None, None, :, None, None, None, None]
        self.raw[:, 0, 0, :, 2] = self.truth
        # One possible path and a mixed error that has zero probability.
        self.state[1, 0, 0, 0, 1, 1] = 1
        self.state[1, 4, 0, 1, 1, 0] = 1
        self.calls[1, 0, 0, 0, 1, 1] = 2
        p = 0.2 * 0.7 * 0.5 * 0.04
        result = self.score()
        np.testing.assert_allclose(result["stats"][1], [0.7 - p, p, 32 + 32 * p])
        np.testing.assert_allclose(result["group"][2, 1, :, 0, 2], 0.85 - p / 2)
        np.testing.assert_allclose(result["group"][2, 0], result["group"][1, 0])

    def test_first_gain_within_tolerance(self):
        scores = np.zeros((3, 5, 8, 2, 85))
        scores[..., 5] = 2e-12
        scores[..., 6] = 2.5e-12
        _, chosen = _choose(scores)
        np.testing.assert_array_equal(chosen, 1)

    def test_validation(self):
        for x, bad in [
            (self.index, 2),
            (self.raw, -2),
            (self.state, 4),
            (self.calls, 3),
            (self.mass, -1),
        ]:
            old = x.flat[-1]
            x.flat[-1] = bad
            with self.assertRaises(ValueError):
                self.score()
            x.flat[-1] = old
