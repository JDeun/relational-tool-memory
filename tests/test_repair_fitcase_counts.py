"""Small broadcast fixtures for R7293 policy audits."""

import unittest

import numpy as np
from rtm_repair_fitcase_counts import reduce_votes


class FitcaseCounts(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7293)
        self.index = rng.permutation(np.repeat(list(np.ndindex(8, 2, 2)), 4, axis=0))
        self.truth = 1 - 2 * self.index[:, 2]
        self.mass = rng.dirichlet(np.ones(17), size=(5, 5))
        self.votes = np.zeros((2, 1, 128, 245), np.int8)
        self.f = {
            "votes": np.broadcast_to(self.votes, (2, 544, 128, 245)),
            "small": np.zeros((2, 544, 128), np.int8),
            "old": np.zeros((2, 21, 128, 245), np.int8),
            "stages": np.zeros((17, 4, 2, 2, 2, 16, 8), np.int8),
            "actions": np.zeros((2, 2, 544, 128, 2), np.int8),
            "part": np.zeros((2, 128, 2, 2)),
            "u": np.full((2, 2, 128, 2, 2), 0.5),
        }
        self.f["stages"][..., 3] = 5

    def score(self):
        return reduce_votes(self.index, self.f, self.mass)

    def test_column_layout_and_slots(self):
        self.votes[0, 0, :, 0] = self.truth
        self.votes[1, 0, :, 1:] = -self.truth[:, None]
        self.f["small"][0] = -self.truth
        self.f["stages"][..., 11, 0] = 9
        self.f["old"][0, 9, :, 0] = self.truth
        self.f["old"][1, 9, :, 1:] = self.truth[:, None]
        self.f["old"][0, 5, :, 0] = -self.truth
        want = np.full((8, 2, 498), 0.5)
        want[:, 0, 0] = 1
        want[:, 0, 1] = 0
        want[5, 0, 2] = 0.75
        want[:, 0, 5] = 0
        want[5, 1, 10:254] = 0.75
        want[:, 1, 254:] = 0
        np.testing.assert_allclose(self.score()["group"], want, atol=1e-12, rtol=0)

    def test_path_mass_and_display_frequencies(self):
        self.mass[0] = np.eye(5, 17)
        actions = self.f["actions"]
        actions[0, 0, :, :, 1] = 1
        actions[1, 1, :, :, 0] = 2
        for row in [(0, 0, 1, 1, 1), (4, 0, 1, 1, 0)]:
            path = np.ravel_multi_index(row, (17, 4, 2, 2, 2))
            self.f["small"][1, path] = self.truth
            actions[1, 0, path] = 3
        # The second path has perfect repetition and cannot have mixed errors.
        prob = 0.2 * 0.7 * 0.5 * 0.04
        want = [
            [[0.5, 0.5, 0, 0], [1, 0, 0, 0]],
            [[1 - prob, 0, 0, prob], [0.5, 0, 0.5, 0]],
        ]
        result = self.score()
        np.testing.assert_allclose(result["frequency"], want)
        np.testing.assert_allclose(result["group"][:, 1, 1], 0.5 + prob / 2)

    def test_prediction_targets_and_ties(self):
        take = self.index[:, 0] == 3
        self.f["part"][1, take, :, 0] = self.truth[take, None]
        self.f["part"][1, take, :, 1] = [1e-12, -1e-12]
        self.f["part"][0, take, :, 0] = -self.truth[take, None]
        self.f["u"][:, 1, take, :, 0] = [1, 0]
        want = np.zeros((8, 2, 2))
        want[3] = [[0.125, 0.5], [0.125, 0]]
        np.testing.assert_allclose(self.score()["brier"], want)

    def test_validation(self):
        for key, bad in [("part", np.nan), ("u", 1.01), ("actions", 4), ("old", 2)]:
            x = self.f[key]
            old = x.flat[-1]
            x.flat[-1] = bad
            with self.assertRaises(ValueError):
                self.score()
            x.flat[-1] = old
