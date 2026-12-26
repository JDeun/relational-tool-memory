"""Synthetic paths with known gains, losses and matched external controls."""

import unittest

import numpy as np
from rtm_repair_reweigh_counts import reduce_votes


class ReweighCounts(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7275)
        self.index = rng.permutation(np.repeat(list(np.ndindex(8, 2, 2)), 4, axis=0))
        self.truth = 1 - 2 * self.index[:, 2]
        self.raw = np.zeros((2, 13, 128, 83), np.int8)
        self.mass = rng.dirichlet(np.ones(17), size=(5, 5))
        self.paths = np.zeros((17, 4, 2, 2, 2, 16, 6), np.int8)
        self.paths[..., 3] = 5

    def score(self):
        return reduce_votes(self.index, self.paths, self.raw, self.mass)

    def test_status_gain_loss_and_ties(self):
        for initial, stage in enumerate((5, 6, 7, 8)):
            self.paths[:, initial, ..., 3] = stage
        # Choice zero ties. The two models have opposite correct answers
        # in each state, including both distinct one-error states.
        for stage, polarity in enumerate((1, -1, 1, -1), 5):
            self.raw[0, stage, :, 0] = polarity * self.truth
            self.raw[1, stage, :, 0] = -polarity * self.truth
        groups, effects = self.score()
        want = np.array(
            [
                [[0.7, 0, 0.35], [0.2, 0.05, 0.05], [0.1, 0.05, 0]],
                [[0.7, 0.35, 0], [0.2, 0.05, 0.05], [0.1, 0, 0.05]],
            ]
        )
        np.testing.assert_allclose(effects, want, atol=1e-13)
        np.testing.assert_allclose(groups[:, 0, 3], 0.8)
        np.testing.assert_allclose(groups[:, 1, 3], 0.2)
        np.testing.assert_array_equal(groups[..., 0], 0.5)

    def test_ticket_routing_and_external_order(self):
        self.paths[..., 9, 0] = 12
        self.raw[0, 12, :, 0] = self.truth
        self.raw[0, 12, :, 1:] = self.truth[:, None]
        self.raw[0, 5, :, 1:] = -self.truth[:, None]
        self.raw[1, 5, :, 82] = self.truth
        groups, effects = self.score()
        want = np.full((8, 2, 170), 0.5)
        want[:, 0, 6:88] = 0
        want[:, 1, 87] = 1
        want[4, 0, 0] = 0.75
        want[4, 0, 88:] = 0.75
        np.testing.assert_allclose(groups, want, atol=1e-13)
        np.testing.assert_allclose(effects[0, 0], [1, 1 / 32, 0], atol=1e-13)

    def test_repeat_rate_and_first_probe(self):
        self.mass[0] = np.eye(5, 17)
        self.paths[0, 2, 1, 1, 1, :, 0] = 11
        self.paths[4, :, 0, 1, 0, :, 0] = 12
        self.raw[:, 11, :, 0] = self.truth
        self.raw[:, 12, :, 0] = -self.truth
        groups, effects = self.score()
        # The second path is impossible with perfect repetition.
        earned = 0.5 * 0.2 * 0.1 * 0.5 * 0.04
        np.testing.assert_allclose(effects[:, 0, 1], earned)
        np.testing.assert_array_equal(effects[:, 0, 2], 0)
        np.testing.assert_allclose(groups[..., 0], 0.5 + earned)

    def test_validation(self):
        for value, bad in (
            (self.index, 4),
            (self.paths, 13),
            (self.paths[..., 3], 4),
            (self.raw, 2),
            (self.mass, -1),
        ):
            original = value.flat[-1]
            value.flat[-1] = bad
            with self.assertRaises(ValueError):
                self.score()
            value.flat[-1] = original
