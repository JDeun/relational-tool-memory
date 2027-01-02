"""Small games with known values for the two-sided policy certificate."""

import unittest

import numpy as np
from rtm_repair_twosided_check import certificate


class TwosidedCheck(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7281)
        self.index = rng.permutation(np.repeat(list(np.ndindex(8, 2, 2)), 4, axis=0))
        self.correct = 1 - 2 * self.index[:, 2]
        self.state = np.zeros((17, 4, 2, 2, 2, 16), np.int8)
        self.raw = np.zeros((13, 128, 83), np.int8)
        self.mass = rng.dirichlet(np.ones(17), size=(5, 5))
        self.mix = np.ones(82, np.int64)
        self.mix[:2] = 2049
        self.policy = np.zeros((4, 16, 5), np.int64)
        self.policy[:, :, 2] = 4096

    def run_game(self, pooled=True):
        policy = self.policy
        if not pooled:
            policy = policy[:, 2 * self.index[:, 0] + self.index[:, 1]]
        return certificate(
            self.index, self.state, self.raw, self.mass, policy, self.mix, pooled
        )

    def test_first_best_response_and_frozen_fraction(self):
        self.raw[1, :, 1] = -self.correct
        self.raw[5, :, 2] = -self.correct
        self.raw[3, :, 1:] = -self.correct[:, None]
        self.policy[:, :, 1:3] = [1024, 3072]
        expected = np.zeros((82, 3))
        expected[:2] = [[0.125, 0.5, 0.5 * 2049 / 4178], [0.375, 0.5, 0]]
        for pooled in (True, False):
            np.testing.assert_allclose(self.run_game(pooled), expected, atol=1e-13)
        self.mix[:2] = [2048, 2050]
        expected[:2, 2] = [0, 0.5 * 2050 / 4178]
        np.testing.assert_allclose(self.run_game(), expected, atol=1e-13)

    def test_slot_decisions_cannot_cherry_pick_tickets(self):
        self.raw[1, :, 0] = 1
        self.raw[5, :, 0] = -1
        np.testing.assert_allclose(self.run_game(), 0, atol=1e-13)
        result = self.run_game(False)
        np.testing.assert_allclose(result[:, 0], 0, atol=1e-13)
        np.testing.assert_allclose(result[:, 1], 0.5)
        np.testing.assert_allclose(result[:, 2], 0.5 * self.mix / 4178)

    def test_orientation_law_and_repeated_errors(self):
        self.mass[0] = np.eye(5, 17)
        self.state[:] = 1
        self.state[0, 0, 1, 1, 1] = 0
        self.state[2, 3, :, 0, 1] = 2
        self.state[4, :, :, 0, 1] = 2  # impossible under perfectly repeated errors
        self.state[4, :, :, 1, 1] = 3
        for state in range(4):
            self.raw[5 + state, :, 1 + state] = -self.correct
        p0 = 0.2 * 0.7 * 0.5 * 0.04
        p2 = 0.2 * 0.1 * 0.08
        p3 = 0.2 * 0.2
        gain = np.zeros(82)
        gain[:4] = np.array([p0, 1 - p0 - p2 - p3, p2, p3]) / 2
        expected = np.column_stack([gain, gain, gain * self.mix / 4178])
        for pooled in (True, False):
            np.testing.assert_allclose(self.run_game(pooled), expected, atol=1e-13)

    def test_distinct_actions_per_slot(self):
        # The two one-record actions for orientations 2 and 3 exchange signs.
        self.state[:] = 2
        self.state[..., 12] = 3
        self.raw[[10, 12], :, 0] = self.correct
        self.raw[[9, 11], :, 0] = -self.correct
        self.policy[:, :, 2] = 0
        self.policy[:, :, 3] = 4096
        self.policy[:, 12, 3:] = [0, 4096]
        for pooled in (True, False):
            c = self.run_game(pooled)
            np.testing.assert_allclose(c[:, :2], 0.5)
            np.testing.assert_allclose(c[:, 2], 0.5 * self.mix / 4178)

    def test_validation(self):
        for item, bad in (
            (self.raw, 2),
            (self.state, 4),
            (self.index, -1),
            (self.policy, 1),
            (self.mix, 0),
            (self.mass, np.nan),
        ):
            old = item.flat[-1]
            item.flat[-1] = bad
            with self.assertRaises(ValueError):
                self.run_game()
            item.flat[-1] = old
        self.mix[:2] = [4098, 0]
        with self.assertRaises(ValueError):
            self.run_game()
