"""Synthetic branch enumeration for R7215."""

import unittest

import numpy as np
from rtm_repair_gainpair_counts import rates, usage


class GainPairCounts(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7215)
        self.index = self.rng.permutation(
            np.repeat(list(np.ndindex(8, 2, 2)), 4, axis=0)
        )
        self.truth = 1 - 2 * self.index[:, 2]
        self.mass = self.rng.dirichlet(np.ones(17), size=(5, 5))
        path = (17, 4, 2, 2, 2, 16)
        self.state = self.rng.integers(0, 4, path, dtype=np.int8)
        self.mode = self.rng.integers(0, 3, path, dtype=np.int8)
        self.bank = self.rng.integers(-1, 2, (2, 4, 3, 5, 128), dtype=np.int8)

    def test_joint_state_and_mode_by_event_enumeration(self):
        result = rates(self.index, self.bank, self.state, self.mass, self.mode)
        usage_rates = usage(self.mode, self.mass)
        self.assertEqual(result.shape, (8, 5, 5, 2, 5))
        self.assertEqual(usage_rates.shape, (5, 5, 3))
        np.testing.assert_allclose(usage_rates.sum(-1), 1, atol=1e-14, rtol=0)
        slots = 2 * self.index[:, 0] + self.index[:, 1]
        hits = np.where(self.bank == 0, 0.5, self.bank == self.truth)
        tickets = np.arange(128)
        priors = (
            (0.7, 0.1, 0.1, 0.1),
            (1, 0, 0, 0),
            (0.8, 0, 0.1, 0.1),
            (0.5, 0.3, 0.1, 0.1),
            (0, 0, 0.5, 0.5),
        )
        for i, j in enumerate([1, 3, 2, 4, 0]):
            c = j / 4
            expected = np.zeros((128, 2, 5))
            chosen = np.zeros(3)
            for k, w, v, b, t in np.ndindex(17, 4, 2, 2, 2):
                chance = (
                    priors[i][w]
                    * 0.5
                    * (0.8, 0.2)[b]
                    * ((1 - c) * (0.8, 0.2)[t] + c * (b == t))
                )
                p = chance * self.mass[i, j, k]
                if p == 0:
                    continue
                final = self.state[k, w, v, b, t, slots]
                rule = self.mode[k, w, v, b, t, slots]
                chosen += p * np.bincount(rule, minlength=3) / 128
                expected += p * hits[:, final, rule, :, tickets]
            np.testing.assert_allclose(usage_rates[i, j], chosen, atol=1e-12, rtol=0)
            for g in range(8):
                scores = expected[self.index[:, 0] == g].mean(0)
                np.testing.assert_allclose(result[g, i, j], scores, atol=1e-12, rtol=0)

    def test_unconditional_bank_and_different_widths(self):
        for n in (1, 81, 149):
            bank = self.rng.integers(-1, 2, (2, 4, n, 128), dtype=np.int8)
            without = rates(self.index, bank, self.state, self.mass)
            with_mode = rates(
                self.index,
                np.repeat(bank[:, :, None], 3, axis=2),
                self.state,
                self.mass,
                self.mode,
            )
            self.assertEqual(without.shape, (8, 5, 5, 2, n))
            np.testing.assert_allclose(without, with_mode, atol=1e-14, rtol=0)

    def test_groups_are_not_leave_one_out_scores(self):
        self.mass.fill(0)
        self.mass[:, :, 0] = 1
        self.bank.fill(0)
        self.state[0] = 2
        self.mode[0] = 0
        self.mode[0, ..., 4] = 1
        self.mode[0, ..., 5] = 2
        self.bank[:, 2, 1] = self.truth
        self.bank[:, 2, 2] = -self.truth
        self.bank[:, 2, 2, 1] = self.truth
        result = rates(self.index, self.bank, self.state, self.mass, self.mode)
        np.testing.assert_array_equal(result[2, ..., 1], 1)
        np.testing.assert_array_equal(result[[0, 1, 3, 4, 5, 6, 7]], 0.5)
        np.testing.assert_array_equal(result[2, ..., 0], 0.5)
        target = np.broadcast_to([14 / 16, 1 / 16, 1 / 16], (5, 5, 3))
        np.testing.assert_array_equal(usage(self.mode, self.mass), target)

    def test_prevents_state_mode_factorization(self):
        self.mode[:] = self.state % 3
        self.bank[:] = -self.truth
        for i in range(4):
            self.bank[:, i, i % 3] = self.truth
        result = rates(self.index, self.bank, self.state, self.mass, self.mode)
        np.testing.assert_allclose(result, 1, atol=1e-14, rtol=0)

    def test_invalid_layout_and_values(self):
        for bank, mode in ((self.bank, None), (self.bank[:, :, 0], self.mode)):
            with self.assertRaises(ValueError):
                rates(self.index, bank, self.state, self.mass, mode)
        for x in (self.index, self.mass, self.bank, self.state, self.mode):
            original = x.flat[0]
            x.flat[0] = 9
            with self.assertRaises(ValueError):
                rates(self.index, self.bank, self.state, self.mass, self.mode)
            x.flat[0] = original
        self.mode.flat[0] = 3
        with self.assertRaises(ValueError):
            usage(self.mode, self.mass)
