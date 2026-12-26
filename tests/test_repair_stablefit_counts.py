"""R7308. Synthetic checks of score layout, activation and orientation weighting."""

import unittest

import numpy as np
from rtm_repair_stablefit_counts import reduce_votes


class StableCounts(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7308)
        self.index = rng.permutation(np.repeat(list(np.ndindex(8, 2, 2)), 4, axis=0))
        self.truth = 1 - 2 * self.index[:, 2]
        self.mass = rng.dirichlet(np.ones(17), size=(5, 5))
        self.upper = np.full((2, 4, 128), 0.5)
        self.votes = np.zeros((2, 1, 128, 245), np.int8)
        self.f = {
            "votes": np.broadcast_to(self.votes, (2, 544, 128, 245)),
            "small": np.zeros((2, 544, 128), np.int8),
            "old": np.zeros((2, 21, 128, 245), np.int8),
            "stages": np.zeros((17, 4, 2, 2, 2, 16, 8), np.int8),
            "actions": np.zeros((2, 2, 544, 128, 2), np.int8),
        }
        self.f["stages"][..., 3] = 5

    def score(self):
        return reduce_votes(self.index, self.f, self.mass, self.upper)

    def test_columns_and_language_slot(self):
        self.votes[0, 0, :, 0] = self.truth
        self.votes[1, 0, :, 1:] = -self.truth[:, None]
        self.f["small"][0] = -self.truth
        self.f["stages"][..., 7, 0] = 11
        self.f["old"][0, 11, :, 0] = self.truth
        self.f["old"][1, 11, :, 1:] = self.truth[:, None]
        self.f["old"][0, 5, :, 0] = -self.truth
        expected = np.full((8, 2, 498), 0.5)
        expected[:, 0, 0] = 1
        expected[:, 0, 1] = 0
        expected[3, 0, 2] = 0.75
        expected[:, 0, 5] = 0
        expected[3, 1, 10:254] = 0.75
        expected[:, 1, 254:] = 0
        r = self.score()
        np.testing.assert_allclose(r["group"], expected, atol=1e-12)
        np.testing.assert_allclose(r["freq"][:, 2], [15 / 16, 0])

    def test_paths_and_ceilings(self):
        self.mass[0] = np.eye(5, 17)
        self.upper[0, 0] = 0
        self.upper[0, 3] = 1
        self.upper[1, 1] = 1
        self.f["actions"][0, 0, :, :, :1] = 1
        self.f["actions"][1, 1] = 1
        self.f["old"][1, 12, :, 0] = 1
        self.f["stages"][..., 4, 3] = 6
        slot = 2 * self.index[:, 0] + self.index[:, 1]
        self.upper[1, 1, slot != 4] = 0
        for idx in ((0, 0, 1, 1, 1), (4, 0, 1, 1, 0)):
            path = np.ravel_multi_index(idx, (17, 4, 2, 2, 2))
            self.f["actions"][1, 0, path] = 1
            self.f["stages"][idx + (slice(None), 0)] = 12
            self.f["stages"][idx + (slice(0, 4), 3)] = 8
        # The second path has zero probability under perfect error repetition.
        chance = 0.2 * 0.7 * 0.5 * 0.04
        r = self.score()
        np.testing.assert_allclose(
            r["freq"], [[0.5, 0, 0], [chance, 1, chance]], atol=1e-12
        )
        np.testing.assert_allclose(
            r["oracle"], [0.5 / 16 + chance * 4 / 16, 0.5 + 0.5 / 16]
        )
        # Switching all tied votes to +1 preserves accuracy on balanced targets.
        np.testing.assert_allclose(r["group"][:, :, 0], r["group"][:, :, 2], atol=1e-12)

    def test_bad_inputs(self):
        for key, value in (("actions", 2), ("small", 2), ("old", -2)):
            arr = self.f[key]
            arr.flat[-1] = value
            with self.assertRaises(ValueError):
                self.score()
            arr.flat[-1] = 0
        self.f["stages"][..., 3] = 4
        with self.assertRaises(ValueError):
            self.score()
        self.f["stages"][..., 3] = 5
        self.upper[1, 2, 3] = 0.3
        with self.assertRaises(ValueError):
            self.score()
