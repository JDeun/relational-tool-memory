"""Synthetic tests for R7179 channel attribution and selective use."""

import unittest
from itertools import permutations

import numpy as np
from rtm_repair_channelsplit_check import totals


class ChannelSplitCheck(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7179)
        self.index = self.rng.permutation(
            np.repeat(list(np.ndindex(8, 2, 2)), 4, axis=0)
        )
        self.truth = 1 - 2 * self.index[:, 2]
        self.parts = np.zeros((5, 128))
        self.text = np.zeros((4, 128))
        self.u = np.zeros(128)

    def report(self):
        return totals(self.parts, self.text, self.u, self.index)

    def test_shapley_matches_permutation_average(self):
        self.parts[:] = self.rng.integers(-3, 4, size=self.parts.shape)
        self.text[:] = self.rng.integers(-1, 2, size=self.text.shape)
        self.u[:] = self.rng.integers(-1, 2, size=128)
        result = self.report()
        scores = np.zeros(32)
        changes = np.zeros(5)
        for order in permutations(range(5)):
            running = np.zeros(128)
            mask = 0
            scores[0] = 0.5
            for bit in order:
                running += self.parts[bit]
                mask += 1 << bit
                scores[mask] = np.where(
                    running == 0, 0.5, np.sign(running) == self.truth
                ).mean()
                changes[bit] += scores[mask] - scores[mask ^ (1 << bit)]
        np.testing.assert_array_equal(result["subset"], scores)
        np.testing.assert_allclose(result["credit"], changes / 120, atol=1e-15)
        self.assertAlmostEqual(result["credit"].sum(), scores[-1] - 0.5)
        self.assertEqual(scores[-1], result["mean"][1])

        close = np.abs(self.text.sum(0)) < 2
        old = self.u * self.truth
        new = np.sign(self.parts.sum(0)) * self.truth
        hits = (
            np.stack([old, new, np.where(close, new, old), np.where(close, old, new)])
            / 2
            + 0.5
        )
        np.testing.assert_array_equal(result["mean"], hits.mean(1))
        for g in range(8):
            means = hits[:, self.index[:, 0] != g].mean(1)
            np.testing.assert_allclose(
                result["leave"][g], means[2] - means[[0, 1, 3]], atol=1e-15
            )

    def test_close_and_majority_include_ties(self):
        self.u[:] = self.truth
        self.parts[3] = -self.truth
        self.u[:8] = 0
        self.parts[3, 4:12] = 0
        # Vote magnitudes of 0, 1, 2, 3. Values exactly on the boundary abstain.
        self.text[0, 32:] = 1
        self.text[1, 64:] = 1
        self.text[2, 96:] = 1
        self.text[3, :] = 1e-12
        result = self.report()
        np.testing.assert_array_equal(result["cells"], [[64, 60, 112], [64, 64, 128]])
        np.testing.assert_array_equal(result["credit"], [0, 0, 0, -120 / 256, 0])
        np.testing.assert_array_equal(
            result["mean"], np.array([248, 8, 136, 120]) / 256
        )

    def test_threshold_is_on_the_transformed_logit(self):
        self.parts[0] = self.truth * 2e-12
        self.u[:] = -self.truth * 1e-12
        result = self.report()
        np.testing.assert_array_equal(result["cells"], [[128, 0, 0], [0, 0, 0]])
        np.testing.assert_array_equal(result["subset"], 0.5)
        self.parts[0] *= 1.01
        self.u *= 1.01
        result = self.report()
        np.testing.assert_array_equal(result["cells"], [[128, 128, -256], [0, 0, 0]])
        np.testing.assert_array_equal(result["mean"], [0, 1, 1, 0])

    def test_half_credit_threshold_and_strict_group_removal(self):
        by_group = [np.flatnonzero(self.index[:, 0] == g) for g in range(8)]
        majority = [row[0] for row in by_group]
        self.u[majority] = self.truth[majority]
        self.text[:2, majority] = -1
        for rows, expected in (
            ([by_group[g][1] for g in range(3)], True),
            ([by_group[g][1] for g in range(2)], False),
            (by_group[3][1:4], False),
        ):
            self.parts.fill(0)
            self.parts[0, rows] = self.truth[rows]
            result = self.report()
            np.testing.assert_array_equal(result["accepted"], [expected, True, True])
            np.testing.assert_array_equal(
                result["delta"], np.array([len(rows), 8, 8 + len(rows)]) / 256
            )
        self.assertEqual(result["leave"][3, 0], 0)

    def test_bad_input(self):
        for values in (self.parts, self.text, self.u):
            values.flat[-1] = np.nan
            with self.assertRaises(ValueError):
                self.report()
            values.flat[-1] = 0
        self.index[0, 1] ^= 1
        with self.assertRaises(ValueError):
            self.report()
