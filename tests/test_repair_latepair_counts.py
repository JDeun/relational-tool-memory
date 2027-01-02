"""Synthetic coverage of R7191 and R7194 independent counts."""

import unittest

import numpy as np
from rtm_repair_latepair_counts import clean, transfer


class LatePairCounts(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7191)
        self.index = self.rng.permutation(
            np.repeat(list(np.ndindex(8, 2, 2)), 4, axis=0)
        )
        self.truth = 1 - 2 * self.index[:, 2]
        self.choice = np.zeros((2, 118, 128), np.int8)
        self.bank = np.zeros((2, 4, 68, 128), np.int8)
        self.state = np.ones((17, 4, 2, 2, 2, 7, 16), np.int8)
        self.mass = np.zeros((2, 5, 5, 17))
        self.mass[0, :, :, 0] = 1
        self.mass[1, :, :, 16] = 1

    def transfer(self):
        return transfer(self.bank, self.state, self.mass, self.index)

    def test_clean_control_indices_and_order(self):
        self.choice[:] = self.rng.integers(-1, 2, size=self.choice.shape)
        result = clean(self.choice, self.index)
        self.assertEqual(
            set(result), {"mean", "delta0", "delta46", "leave0", "leave46"}
        )
        hits = np.where(self.choice == 0, 0.5, self.choice == self.truth)
        np.testing.assert_array_equal(result["mean"], hits.mean(-1))
        controls = [
            i for i in range(118) if i not in {*range(2, 9), 50, 73, 74, *range(94, 99)}
        ]
        for g in range(-1, 8):
            averages = hits[..., self.index[:, 0] != g].mean(-1)
            for model, row in enumerate(averages):
                best = max(row[i] for i in controls)
                for reader, refs in (
                    (0, [row[74], row[94], row[98], row[73], best]),
                    (46, [row[95], row[97], row[98], row[73], best, row[50]]),
                ):
                    actual = (
                        result[f"delta{reader}"]
                        if g == -1
                        else result[f"leave{reader}"][g]
                    )
                    np.testing.assert_allclose(
                        actual[model], row[50 + reader] - refs, atol=1e-15
                    )

    def test_conditional_means_match_single_world_draws(self):
        self.bank[:] = self.rng.integers(-1, 2, size=self.bank.shape)
        self.state[:] = self.rng.integers(0, 4, size=self.state.shape)
        self.state[1:, ..., :5, :] = self.state[0, ..., :5, :]
        self.mass[:] = self.rng.dirichlet(np.ones(17), size=(2, 5, 5))
        result = self.transfer()
        self.assertEqual(result["mean"].shape, (5, 5, 2, 7, 68))
        hits = np.where(self.bank == 0, 0.5, self.bank == self.truth)
        slots = 2 * self.index[:, 0] + self.index[:, 1]
        for i, j, prior in (
            (0, 2, [0.7, 0.1, 0.1, 0.1]),
            (1, 0, [1, 0, 0, 0]),
            (4, 4, [0, 0, 0.5, 0.5]),
        ):
            c = j / 4
            expected = np.zeros((2, 7, 68))
            for w, v, b, t in np.ndindex(4, 2, 2, 2):
                prob = (
                    prior[w]
                    / 2
                    * (0.8, 0.2)[b]
                    * (c * (b == t) + (1 - c) * (0.8, 0.2)[t])
                )
                if not prob:
                    continue
                for policy in range(7):
                    law = (1,) if policy < 5 else self.mass[policy - 5, i, j]
                    for k, pk in enumerate(law):
                        rows = self.state[k, w, v, b, t, policy, slots]
                        expected[:, policy] += (
                            prob * pk * hits[:, rows, :, np.arange(128)].mean(0)
                        )
            np.testing.assert_allclose(
                result["mean"][i, j], expected, atol=1e-12, rtol=0
            )

    def test_transfer_prior_and_persistence_scope(self):
        self.bank[:, 0, [0, 46, 67]] = self.truth
        self.bank[:, 2, 0] = self.truth
        # With probability 0.7 the trusted policy returns state 2.
        # All other cases return state 1. Direct reader 67 ties in either.
        self.state[16, 0, ..., 6, :] = 2
        for b, t in np.ndindex(2, 2):
            self.state[:, :, :, b, t, 3] = int(b != t)
            self.state[:, :, :, b, t, 4] = b
        # The strongest fixed policy has 84% chance of state 0 on average.
        # Optimizing before averaging persistence would inflate its score.
        result = self.transfer()
        for model in range(2):
            np.testing.assert_allclose(
                result["delta0"][model], [0.35] * 5 + [-0.07], atol=1e-15
            )
            np.testing.assert_allclose(
                result["delta46"][model], [0] * 5 + [-0.35, -0.42], atol=1e-15
            )

    def test_reselect_direct_for_each_subset(self):
        self.state[..., 6, :] = 0
        self.bank[:, 0, [0, 46]] = self.truth
        for reader, g in ((1, 1), (49, 6)):
            self.bank[:, 0, reader] = np.where(self.index[:, 0] == g, 0, self.truth)
        self.bank[:, 1, 43] = self.truth
        self.choice[:, 50:] = self.bank[:, 0]
        self.choice[:, 9] = self.truth
        base, noisy = clean(self.choice, self.index), self.transfer()
        for reader in (0, 46):
            self.assertEqual(noisy[f"leave{reader}"].shape, (8, 2, 6 + (reader == 46)))
            np.testing.assert_array_equal(base[f"delta{reader}"][:, 4], 0)
            np.testing.assert_array_equal(noisy[f"delta{reader}"][:, 4], 1 / 16)
            np.testing.assert_array_equal(noisy[f"leave{reader}"][[1, 6], :, 4], 0)
            np.testing.assert_array_equal(noisy[f"leave{reader}"][2, :, 4], 1 / 14)
            np.testing.assert_array_equal(noisy[f"leave{reader}"][..., -1], 0)

    def test_invalid_inputs(self):
        self.choice[0, -1, 0] = 2
        with self.assertRaises(ValueError):
            clean(self.choice, self.index)
        self.mass[0, 0, 0, 0] = 0.9
        with self.assertRaises(ValueError):
            self.transfer()
        self.mass[0, 0, 0, 0] = 1
        self.state[1, 0, 0, 0, 0, 4, 0] = 0
        with self.assertRaises(ValueError):
            self.transfer()
