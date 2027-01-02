"""Synthetic R7224 checks with an independent enumeration of joint errors."""

import unittest

import numpy as np
from rtm_repair_twinrisk_counts import rates

_PROBS = (0.1, 0.125, 0.2, 0.275, 0.3, 0.35)


class TwinRiskCounts(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7224)
        self.index = self.rng.permutation(
            np.repeat(list(np.ndindex(8, 2, 2)), 4, axis=0)
        )
        self.truth = 1 - 2 * self.index[:, 2]
        self.bank = np.zeros((2, 4, 149, 128), np.int8)
        self.state = np.zeros((153, 4, 2, 2, 2, 4, 16), np.int8)
        self.mass = self.rng.dirichlet(np.ones(153), size=6)

    def report(self):
        return rates(self.index, self.bank, self.state, self.mass)

    def test_marginals_and_disagreement(self):
        self.bank[:, 0] = self.truth
        self.bank[:, 1] = -self.truth
        for b, t in np.ndindex(2, 2):
            self.state[:, :, :, b, t, 0] = b
            self.state[:, :, :, b, t, 1] = t
            self.state[:, :, :, b, t, 2] = b != t
            self.state[:, :, :, b, t, 3] = b and t
        groups, wrong = self.report()
        self.assertEqual(groups.shape, (8, 6, 2, 4, 149))
        self.assertEqual(wrong.shape, (6, 4))
        expected = np.array([[p, p, 0.16, p - 0.08] for p in _PROBS])
        np.testing.assert_allclose(wrong, expected, atol=1e-14, rtol=0)
        np.testing.assert_allclose(
            groups,
            np.broadcast_to(1 - expected[None, :, None, :, None], groups.shape),
            atol=1e-14,
            rtol=0,
        )

    def test_enumerate_calibration_and_joint_errors(self):
        self.bank[:] = self.rng.integers(-1, 2, size=self.bank.shape)
        self.state[:] = self.rng.integers(0, 4, size=self.state.shape)
        self.mass.fill(0)
        tickets = np.arange(128)
        slots = 2 * self.index[:, 0] + self.index[:, 1]
        readers = [0, 23, 68, 148]
        votes = self.bank[:, :, readers]
        hits = np.where(votes == 0, 0.5, votes == self.truth)
        labels = np.array([[1, 1], [-1, -1], [-1, 1], [1, -1]])
        for i in range(6):
            self.mass[i, [i, 72 + i, 152 - i]] = [0.2, 0.3, 0.5]
        groups, wrong = self.report()
        for i, p in enumerate(_PROBS):
            answer = np.zeros((128, 2, 4, 4))
            errors = np.zeros(4)
            for k in np.flatnonzero(self.mass[i]):
                for w, v, b, t in np.ndindex(4, 2, 2, 2):
                    weight = self.mass[i, k] * (0.7, 0.1, 0.1, 0.1)[w] / 2
                    weight *= ((0.92 - p, 0.08), (0.08, p - 0.08))[b][t]
                    for a in range(4):
                        selected = self.state[k, w, v, b, t, a]
                        errors[a] += weight * (labels[selected] < 0).mean()
                        answer[:, :, a] += weight * hits[:, selected[slots], :, tickets]
            np.testing.assert_allclose(wrong[i], errors, atol=1e-13, rtol=0)
            for g in range(8):
                reference = answer[self.index[:, 0] == g].mean(0)
                np.testing.assert_allclose(
                    groups[g, i][..., readers], reference, atol=1e-13, rtol=0
                )

    def test_group_language_pair_and_label_fraction(self):
        self.mass.fill(0)
        self.mass[:, 152] = 1
        self.state[152, ..., 6] = 1
        self.state[152, ..., 7] = 2
        self.bank[:, 1] = -self.truth
        self.bank[:, 2] = self.truth
        self.bank[:, 1, 148] = self.truth
        groups, wrong = self.report()
        np.testing.assert_array_equal(wrong, 3 / 32)
        np.testing.assert_array_equal(groups[3, ..., 148], 1)
        np.testing.assert_array_equal(groups[3, ..., :148], 0.5)
        np.testing.assert_array_equal(groups[[0, 1, 2, 4, 5, 6, 7]], 0.5)

    def test_invalid_probabilities_states_and_votes(self):
        for x in (self.mass, self.index, self.state, self.bank):
            old = x.flat[0]
            x.flat[0] = 101
            with self.assertRaises(ValueError):
                self.report()
            x.flat[0] = old
        with self.assertRaises(ValueError):
            rates(self.index, self.bank, self.state[..., 0, :], self.mass)
