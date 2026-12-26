"""Evidence coverage and posterior updates without current target inputs."""

import unittest

import numpy as np
from rtm_repair_memodayblindrank_data import read
from rtm_repair_memodayblindrank_policy import MASS, UNIT, mixture, nearest


class BlindRank(unittest.TestCase):
    def test_tie_and_mass(self):
        np.testing.assert_array_equal(
            nearest(np.arange(1, 16, 2), 2), [0, 2, 2, 4, 4, 6, 6, 8]
        )
        self.assertEqual(sum(MASS), 3 * UNIT)

    def test_order_and_sign_invariance(self):
        rng = np.random.default_rng(18)
        old = rng.choice([-1, 1], size=32)
        rank = rng.permutation(32)
        sites = rank[::4]
        changed = rng.random((12, 8)) < 0.5
        base = mixture(old, rank, sites, changed)
        perm = rng.permutation(8)
        alt = mixture(-old, rank, sites[perm], changed[:, perm])
        np.testing.assert_array_equal(base + alt, 8)

    def test_hidden_bound(self):
        self.assertTrue(read(9434)["reproduced"])
        np.testing.assert_array_equal(read(9433)["hidden"][:, 0], 4)
