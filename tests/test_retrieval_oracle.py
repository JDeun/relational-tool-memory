"""Enumerate synthetic readout and check assignments under a binding budget."""

import unittest
from itertools import product

import numpy as np
import rtm_retrieval_oracle as oracle


def _risk(prob, truth, check):
    # Marginalize over the two actual mapping outcomes, including the check fee.
    prior = 0.75 * prob + 0.25 * (1 - prob)
    stable = np.where(check, prob, prior)
    flipped = np.where(check, 1 - prob, prior)
    return (
        0.75 * (stable - truth) ** 2
        + 0.25 * (flipped - (1 - truth)) ** 2
        + 0.04 * check
    )


class RetrievalOracle(unittest.TestCase):
    def test_joint_enumeration_and_matched_privileges(self):
        y = np.tile([0, 1], 24)
        p = np.full((3, 48), 0.5)
        p[:, :4] = [
            [0.14, 0.96, 0.40, 0.45],
            [0.32, 0.39, 0.38, 0.75],
            [0.31, 0.78, 0.08, 0.19],
        ]
        # Ten perfect requests have strictly greater savings than the four
        # candidates. The remaining 34 are neutral and never worth checking.
        p[:, 4:14] = y[4:14]
        fixed = np.zeros(48, bool)
        fixed[[1, 3]] = True
        fixed[4:14] = True
        result = oracle.limits(p, y, fixed)
        self.assertEqual(result["cost"].shape, (2, 3))
        self.assertEqual(result["mask"].shape, (2, 3, 48))
        expected = np.zeros((2, 3))
        for j, allowed in enumerate(((1,), (1, 0), (1, 0, 2))):
            for mode in range(2):
                best = np.inf
                for selected in product(allowed, repeat=4):
                    prob = p[1].copy()
                    prob[:4] = p[list(selected), np.arange(4)]
                    for checks in product((False, True), repeat=4):
                        mask = fixed.copy()
                        mask[:4] = checks
                        if mask.sum() > 12 or (
                            not mode and not np.array_equal(mask, fixed)
                        ):
                            continue
                        risk = _risk(prob, y, mask)
                        if risk.sum() < best:
                            best = risk.sum()
                            best_mask = mask
                            best_items = risk
                            best_choice = selected
                expected[mode, j] = best / 48
                np.testing.assert_array_equal(result["mask"][mode, j], best_mask)
                np.testing.assert_array_equal(result["choice"][j, :4], best_choice)
                np.testing.assert_allclose(result["item"][mode, j], best_items)
                np.testing.assert_allclose(
                    result["tool"][mode, j], best_items.reshape(12, 4).mean(1)
                )
        np.testing.assert_allclose(result["cost"], expected)
        np.testing.assert_allclose(
            result["gain"], expected[:, :1] - expected, atol=1e-15
        )
        self.assertLess(expected[1, 0], expected[0, 0])
        self.assertTrue((np.diff(expected, axis=1) < 0).all())

    def test_ties_unused_budget_and_complements(self):
        p = np.full((3, 48), 0.5)
        p[:, :3] = [0.125, 0.75, 0.5]
        y = np.arange(48) % 2
        mask = np.arange(48) == 2
        result = oracle.limits(p, y, mask)
        np.testing.assert_array_equal(result["choice"], 1)
        np.testing.assert_array_equal(result["gain"], 0)
        np.testing.assert_array_equal(result["mask"][1].sum(axis=1), 2)
        np.testing.assert_array_equal(result["mask"][1, :, :2], True)
        np.testing.assert_allclose(result["item"][:, :, 2], [[0.29] * 3, [0.25] * 3])
        opposite = oracle.limits(1 - p, 1 - y, mask)
        for key in ("cost", "gain", "mask", "choice", "item", "tool"):
            np.testing.assert_array_equal(result[key], opposite[key])
        np.testing.assert_array_equal(opposite["prob"], 1 - result["prob"])

    def test_invalid_input(self):
        p = np.full((3, 48), 0.5)
        y = np.zeros(48)
        mask = np.zeros(48, bool)
        for bad in (
            (p[1:], y, mask),
            (p * np.nan, y, mask),
            (p + 1, y, mask),
            (p, y + 0.2, mask),
            (p, y, mask.astype(int)),
            (p, y, np.arange(48) < 13),
        ):
            with self.assertRaises(ValueError):
                oracle.limits(*bad)
