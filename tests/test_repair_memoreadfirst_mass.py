"""Synthetic checks of rule support after one exact observation."""

import unittest

import numpy as np
from rtm_repair_memopair_direct import NAMES, direct
from rtm_repair_memopair_support import table
from rtm_repair_memoreadfirst_mass import weights


class TestReadFirstMass(unittest.TestCase):
    def test_pool_before_filtering_and_split_ties(self):
        # Each zero record splits 1/8 to all candidates. The exact records
        # each give double weight to rule 0. With reply 1 at state 0 the
        # surviving supports in units of five are 17, 1, 1, 1.
        sim = np.zeros((2, 80))
        sim[:, :40] = np.log(2) / 16
        obs = np.zeros((2, 80, 8), dtype=int)
        obs[:, :40] = [1, 1, 1, 1, 0, 0, 0, 0]
        mass = weights(sim, obs, [0, 0], [1, 0])
        self.assertEqual(mass.dtype, np.float64)
        np.testing.assert_allclose(mass[0], np.array([17, 0, 1, 0, 1, 0, 0, 1]) / 20)
        np.testing.assert_allclose(mass[1], np.array([0, 1, 0, 1, 0, 1, 1, 0]) / 4)
        np.testing.assert_allclose(weights(sim - 0.25, obs, [0, 0], [1, 0]), mass)

    def test_matches_sum_and_row_reads_in_display_order(self):
        rng = np.random.default_rng(8305)
        n = 32
        sim = rng.uniform(-0.35, 0.35, size=(n, 80))
        rules = table()
        obs = np.tile(rules, (n, 10, 1))
        for row in range(n):
            for i in range(8, 80):
                obs[row, i, rng.choice(8, 2, replace=False)] ^= 1
        choice = np.arange(n) % 8
        reply = (np.arange(n) // 8) % 2
        rows = np.arange(n)
        display = np.stack([rng.permutation(8) for _ in range(n)])
        raw = direct(sim, obs, choice, choice, display)[rows, reply, :, 0]
        mass = weights(sim, obs, choice, reply)
        np.testing.assert_allclose(mass.sum(axis=1), 1)
        self.assertTrue((mass >= 0).all())
        np.testing.assert_array_equal(mass[rules[:, choice].T != reply[:, None]], 0)
        best = rules[mass.argmax(axis=1)]
        marginal = mass @ rules > mass @ (1 - rules)
        self.assertTrue((marginal != best).any())
        for name, value in (("sum16", best), ("row16", marginal)):
            np.testing.assert_array_equal(
                np.take_along_axis(value, display, axis=1), raw[:, :, NAMES.index(name)]
            )

    def test_all_nearest_ties_resolved_without_choosing_a_winner(self):
        obs = np.zeros((16, 80, 8), int)
        sim = np.tile(np.linspace(-1, 1, 80), (16, 1))
        choice, reply = np.divmod(np.arange(16), 2)
        mass = weights(sim, obs, choice, reply)
        np.testing.assert_allclose(mass, (table()[:, choice].T == reply[:, None]) / 4)

    def test_tiny_support_is_retained_but_zero_fails(self):
        obs = np.zeros((2, 80, 8), int)
        obs[:] = table()[0]
        obs[:, -1] = table()[1]
        sim = np.ones((2, 80))
        sim[:, -1] = -1
        mass = weights(sim, obs, [0, 0], [1, 0])
        np.testing.assert_array_equal(mass, np.eye(8)[:2])
        obs[1, -1] = table()[0]
        with self.assertRaisesRegex(ValueError, "support"):
            weights(sim, obs, [0, 0], [1, 0])

    def test_reject_invalid_data(self):
        sim = np.zeros((1, 80))
        obs = np.zeros((1, 80, 8), int)
        for i, value in (
            (0, sim[:, :-1]),
            (0, sim.astype(np.float32)),
            (0, sim + np.nan),
            (0, sim + 1.1),
            (1, obs[:, :, :-1]),
            (1, obs + 2),
            (1, obs.astype(float)),
            (2, [8]),
            (2, [-1]),
            (2, [3.0]),
            (3, [2]),
            (3, [[1]]),
        ):
            args = [sim, obs, [0], [0]]
            args[i] = value
            with self.subTest(index=i), self.assertRaises(ValueError):
                weights(*args)
