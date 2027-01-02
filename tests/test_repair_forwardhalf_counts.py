"""Synthetic R7377 checks of budget allocation and paired-world grading."""

import unittest
from math import comb

import numpy as np
from rtm_repair_forwardhalf_counts import counts


class ForwardHalfCounts(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7377)
        self.index = rng.permutation(np.array(list(np.ndindex(8, 2, 8))))
        self.answer = rng.choice([-1, 1], 128)
        self.truth = np.stack((self.answer, -self.answer))
        self.raw = np.zeros((2, 4, 2, 128, 252), np.int8)
        self.env = [
            (p, e) for p in (0.25, 0.50, 0.70, 0.95) for e in (0.05, 0.20, 0.35)
        ]

    def test_all_ties_and_ceiling(self):
        result = counts(self.index, self.truth, self.raw)
        for name, shape in (
            ("groups", (2, 12, 8, 3, 3)),
            ("full", (2, 12, 8)),
            ("off", (2, 12, 8)),
        ):
            self.assertEqual(result[name].shape, shape)
            np.testing.assert_allclose(result[name], 0.5)
        ceiling = result["ceiling"]
        self.assertEqual(ceiling.shape, (12, 3))
        for i, (p, error) in enumerate(self.env):
            w = (1 - p) / 3
            initial = p + w
            checked = max(p, (p + w) * (1 - error)) + 2 * w * (1 - error)
            self.assertAlmostEqual(ceiling[i, 1], (initial + checked) / 2)
            if p == 0.25:
                np.testing.assert_allclose(ceiling[i], 0.75 - error / 2)
            else:
                self.assertGreater(ceiling[i, 0], ceiling[i, 1])
                self.assertGreater(ceiling[i, 1], ceiling[i, 2])

    def test_budget_and_priority_by_slot(self):
        # Split-only and agreement-only correct votes count the two parts of
        # the checked budget; all unchecked votes are wrong.
        self.raw[..., 3] = -1
        self.raw[..., 5] = -1
        self.raw[0, 2:, ..., 5] = 1
        self.raw[1, :2, ..., 5] = 1
        result = counts(self.index, np.ones_like(self.truth), self.raw)
        rate = result["groups"][..., 0]
        np.testing.assert_allclose(rate.sum(0), 0.5)
        for i, (p, _) in enumerate(self.env):
            split = 2 * (1 - p) / 3
            # Condition on the focal slot being split. There are fifteen peers.
            expected = np.zeros(3)
            for n in range(16):
                mass = comb(15, n) * split**n * (1 - split) ** (15 - n)
                expected += (
                    split
                    * mass
                    * np.array([min(1, 8 / (n + 1)), 0.5, max(0, (n - 7) / (n + 1))])
                )
            np.testing.assert_allclose(
                rate[0, i], np.tile(expected, (8, 1)), atol=1e-13
            )
            np.testing.assert_allclose(result["full"][0, i], split)
            np.testing.assert_allclose(result["full"][1, i], 1 - split)

    def test_paired_world_and_rule_methods(self):
        # In both worlds use the agreed history when present, otherwise
        # abstain without a probe and follow its result when inspected.
        for h, b in np.ndindex(4, 2):
            if h < 2:
                self.raw[:, h, b, :, 3] = self.truth[h]
            selected = self.truth[h] if h < 2 else self.truth[b]
            self.raw[:, h, b, :, 5] = selected
            self.raw[:, h, b, :, 249] = selected
            self.raw[:, h, b, :, 251] = self.truth[b]
        self.raw[..., 0] = self.answer
        result = counts(self.index, self.truth, self.raw)
        np.testing.assert_allclose(result["off"], 0.5)
        groups = result["groups"]
        np.testing.assert_allclose(groups[..., 0], groups[..., 1])
        for i, (p, e) in enumerate(self.env):
            w = (1 - p) / 3
            np.testing.assert_allclose(result["full"][:, i], p + 2 * w * (1 - e))
            np.testing.assert_allclose(groups[:, i, :, 1, 2], 0.5 * (p + w + 1 - e))
            best = 0 if p / (p + w) >= 1 - e else 2
            reference = np.broadcast_to(result["ceiling"][i], (2, 8, 3))
            np.testing.assert_allclose(groups[:, i, :, :, best], reference)

    def test_unchecked_controls_ignore_observed_world_and_split_vote(self):
        # Even a nonzero score in method 249 cannot break an unchecked split.
        self.raw[:, :, 1, :, 3] = 1
        self.raw[:, :, 0, :, 249] = 1
        self.raw[:, :, 1, :, 249] = -1
        self.raw[..., 251] = 0
        self.raw[:, :, :, self.index[:, 0] == 3, 0] = 1
        result = counts(self.index, np.ones_like(self.truth), self.raw)
        np.testing.assert_allclose(result["groups"][..., 0], 0.5)
        np.testing.assert_allclose(result["off"][:, :, 3], 1)
        np.testing.assert_allclose(result["off"][:, :, 4], 0.5)
        for i, (p, _) in enumerate(self.env):
            split = 2 * (1 - p) / 3
            np.testing.assert_allclose(
                result["groups"][:, i, :, 1, 2], 0.75 - split / 4
            )

    def test_invalid_inputs(self):
        for index, truth, raw in (
            (self.index[:100], self.truth, self.raw),
            (self.index, self.truth * 0, self.raw),
            (self.index, self.truth, self.raw[..., 1:]),
            (self.index, self.truth, self.raw + 2),
        ):
            with self.assertRaises(ValueError):
                counts(index, truth, raw)
