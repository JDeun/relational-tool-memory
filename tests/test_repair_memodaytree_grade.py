"""Synthetic checks of account grouping, best alternatives and separate gates."""

import unittest

import numpy as np
from rtm_repair_memodaytree_grade import grade


class DayTreeGrade(unittest.TestCase):
    def test_paired_draws_against_explicit_account_copies(self):
        n = 13
        rng = np.random.default_rng(902)
        choice = rng.integers(4, size=(2, n, 4, 5, 6), dtype=np.uint8)
        target = rng.integers(4, size=(n, 4), dtype=np.int64)
        flags = np.arange(n) % 3 == 1
        result = grade(choice, target, flags)
        wins = np.empty(choice.shape, dtype=bool)
        for history in range(n):
            for fork in range(4):
                wins[:, history, fork] = (
                    choice[:, history, fork] == target[history, fork]
                )
        np.testing.assert_array_equal(result["wins"], wins)
        np.testing.assert_array_equal(result["counts"], wins.sum((1, 2)))
        np.testing.assert_array_equal(result["forks"], wins.sum(axis=1))
        np.testing.assert_array_equal(result["special"], wins[:, flags].sum(axis=1))
        samples = np.random.default_rng(843804).integers(n, size=(4096, n))
        samples = np.vstack((np.arange(n), samples))
        for model in range(2):
            # Directly copy all four futures of each selected account.
            hits = wins[model, samples].sum(axis=(1, 2))
            controls = np.column_stack(
                (
                    hits[:, 0, 0],
                    hits[:, 1, 0],
                    hits[:, 2, 5],
                    np.maximum.reduce([hits[:, 2, k] for k in range(1, 5)]),
                    np.maximum.reduce(
                        [hits[:, p, k] for p in range(5) for k in range(1, 5)]
                    ),
                )
            )
            expected = (hits[:, 2, :1] - controls) / (4 * n)
            np.testing.assert_array_equal(result["delta"][model], expected[0])
            np.testing.assert_allclose(
                result["interval"][model],
                np.percentile(expected[1:], (2.5, 97.5), axis=0).T,
                atol=1e-12,
                rtol=0,
            )

    def test_planning_and_reader_gates_are_independent(self):
        choice = np.ones((2, 8, 4, 5, 6), dtype=np.int8)
        choice[:, :, :, 2, 0] = 0
        # First backbone ties the internal reader under the Bayes plan.
        choice[0, :, :, 1, 0] = 0
        # Second backbone ties a different reader under another plan.
        choice[1, :, :, 4, 3] = 0
        result = grade(choice, np.zeros((8, 4), int), np.zeros(8, bool))
        np.testing.assert_array_equal(
            result["delta"], [[1, 0, 1, 1, 1], [1, 1, 1, 1, 0]]
        )
        np.testing.assert_array_equal(result["special"], 0)
        np.testing.assert_array_equal(result["planning"], [False, True])
        np.testing.assert_array_equal(result["internal"], [True, False])

    def test_one_account_gain_has_zero_lower_bound(self):
        choice = np.ones((2, 50, 4, 5, 6), dtype=np.int8)
        choice[:, 0, :, 2, 0] = 0
        result = grade(choice, np.zeros((50, 4), int), np.ones(50, bool))
        np.testing.assert_array_equal(result["special"], result["forks"])
        np.testing.assert_array_equal(result["delta"], 0.02)
        np.testing.assert_array_equal(result["interval"][..., 0], 0)
        self.assertFalse(result["planning"].any() or result["internal"].any())

    def test_invalid_codes_dimensions_and_flags(self):
        x = np.zeros((2, 3, 4, 5, 6), dtype=int)
        y = np.zeros((3, 4), dtype=int)
        flags = np.ones(3, bool)
        for invalid in (x[:, :, :, :4], x.astype(float), x - 1, x + 4):
            with self.assertRaises(ValueError):
                grade(invalid, y, flags)
        for invalid in (y.ravel(), y.astype(bool), y - 1, y + 4):
            with self.assertRaises(ValueError):
                grade(x, invalid, flags)
        for invalid in (flags[:2], flags.astype(int)):
            with self.assertRaises(ValueError):
                grade(x, y, invalid)
