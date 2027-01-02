"""Synthetic checks of stream resampling, conditional counts and decision gates."""

import unittest

import numpy as np
from rtm_repair_memodayflow_grade import grade


def _panel():
    rows = np.arange(128 * 64)
    return (
        np.zeros((2, len(rows), 14), dtype=np.uint8),
        rows * 0,
        rows % 5 == 0,
        rows % 64,
    )


class DayFlowGrade(unittest.TestCase):
    def test_paired_streams_and_competitor_selection(self):
        choice, target, exception, age = _panel()
        rng = np.random.default_rng(457)
        choice[:] = rng.integers(4, size=choice.shape)
        target[:] = rng.integers(4, size=target.shape)
        # Make the strongest alternative vary with stream composition.
        even = np.arange(8192) // 64 % 2 == 0
        choice[:, even, 1] = target[even]
        choice[:, ~even, 1] = (target[~even] + 1) % 4
        choice[:, ~even, 13] = target[~even]
        choice[:, even, 13] = (target[even] + 1) % 4
        age[::9] = 0
        result = grade(choice, target, exception, age)
        draws = np.random.default_rng(845004).integers(128, size=(4096, 128))
        for j in range(2):
            wins = choice[j] == target[:, None]
            np.testing.assert_array_equal(result["wins"][j], wins)
            np.testing.assert_array_equal(result["counts"][j], wins.sum(axis=0))
            np.testing.assert_array_equal(
                result["early"][j], wins[age <= 3].sum(axis=0)
            )
            np.testing.assert_array_equal(
                result["special"][j], wins[exception].sum(axis=0)
            )
            # Copy the 64-order records in sampled order for each arm separately.
            totals = np.empty((4097, 14), dtype=np.int64)
            totals[0] = wins.sum(axis=0)
            for method in range(14):
                block = wins[:, method].reshape(128, 64).sum(axis=1)
                totals[1:, method] = block[draws].sum(axis=1)
            best = np.maximum.reduce([totals[:, i] for i in (1, 2, 10, 11, 12, 13)])
            comparisons = np.column_stack(
                [totals[:, i] for i in (3, 8, 4, 5, 9)] + [best]
            )
            gaps = (totals[:, :1] - comparisons) / 8192
            np.testing.assert_array_equal(result["delta"][j], gaps[0])
            np.testing.assert_allclose(
                result["interval"][j],
                np.percentile(gaps[1:], [2.5, 97.5], axis=0).T,
                atol=1e-12,
                rtol=0,
            )
            self.assertLess(result["interval"][j, 5, 0], result["delta"][j, 5])

    def test_independent_gates_and_thresholds(self):
        choice, target, flags, age = _panel()
        # All controls miss two per stream. One per stream is below the
        # internal threshold but enough for the other two gates.
        choice[:, age < 2, 1:] = 1
        choice[0, age == 1, 9] = 0
        choice[1, :, 8] = 0
        choice[1, :, 5] = 0
        result = grade(choice, target, flags, age)
        np.testing.assert_array_equal(result["adapted"], [True, False])
        np.testing.assert_array_equal(result["feedback"], [True, False])
        np.testing.assert_array_equal(result["internal"], [False, True])
        np.testing.assert_array_equal(result["early"][:, 0], 4 * 128)
        np.testing.assert_array_equal(result["interval"][..., 0], result["delta"])

    def test_concentrated_gain_requires_positive_lower_bound(self):
        choice, target, flags, age = _panel()
        choice[:, :64, 1:] = 1
        flags.fill(False)
        z = grade(choice, target, flags, age)
        np.testing.assert_array_equal(z["delta"], 1 / 128)
        np.testing.assert_array_equal(z["interval"][..., 0], 0)
        np.testing.assert_array_equal(z["special"], 0)
        self.assertFalse(z["adapted"].any())
        self.assertFalse(z["feedback"].any())

    def test_invalid_inputs(self):
        choice, target, flags, age = _panel()
        for args in (
            (choice[:, :-1], target, flags, age),
            (choice + 4, target, flags, age),
            (choice, target - 1, flags, age),
            (choice, target, flags.astype(int), age),
            (choice, target, flags, age.astype(float)),
        ):
            with self.assertRaises(ValueError):
                grade(*args)
