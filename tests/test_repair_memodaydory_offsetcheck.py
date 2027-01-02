"""Hand-computed examples of constant-offset constraints and equal-score ties."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_offsetcheck as checker


def toy():
    # Two old and two new rows. Each output lists extrema for k = 0, 1, 2.
    scores = np.array([[0, 2, 1, 0], [1, 1, 2, 2], [1, 2, 0, 3]], dtype=np.float64)
    goal = np.array([[1, 0, 0, 1], [1, 1, 0, 0], [0, 1, 1, 0]], dtype=bool)
    truth = np.array([[1, 1], [1, 1], [0, 1]], dtype=bool)
    impossible = [-1, -1, -1, -1]
    bounds = np.array(
        [
            [impossible, [1, 1, 0, 2], [1, 2, 0, 2]],
            [[2, 2, 0, 0], [2, 2, 0, 0], [0, 2, 0, 2]],
            [[2, 2, 0, 0], [1, 2, 0, 1], [1, 2, 0, 1]],
        ],
        dtype=np.int64,
    )
    return scores, goal, truth, bounds


class OffsetCheck(unittest.TestCase):
    def test_two_targets_and_budgets(self):
        args = toy()
        for x in args:
            x.flags.writeable = False
        self.assertIsNone(checker.audit(*args))
        # The second example permits both minima but not at one common threshold.
        self.assertIsNone(checker.audit(*(x[1:2] for x in args)))

    def test_tied_extreme_values(self):
        labels = np.array([[True, False, False, True]])
        expected = np.array([[[-1] * 4, [1] * 4, [1] * 4]], np.int64)
        for score in (np.finfo(float).max, -np.finfo(float).max, 0.0):
            values = np.full((1, 4), score, dtype=np.float64)
            self.assertIsNone(checker.audit(values, labels, labels[:, :2], expected))
        # Adjacent floats admit a cut at the lower score, even without a midpoint.
        values = np.array([[1.0, np.nextafter(1.0, 2.0), 1.0, np.nextafter(1.0, 2.0)]])
        labels = np.array([[False, True, False, True]])
        expected = np.array([[[0] * 4, [0, 1, 0, 1], [0, 1, 0, 1]]], np.int64)
        self.assertIsNone(checker.audit(values, labels, labels[:, :2], expected))

    def test_unequal_old_and_new_sizes(self):
        scores = np.array([[1.0, 2.0, 2.0]])
        goal = np.array([[False, True, False]])
        truth = np.array([[True, True]])
        expected = np.array([[[1, 1, 0, 2], [1, 1, 0, 2]]], np.int64)
        self.assertIsNone(checker.audit(scores, goal, truth, expected))

    def test_disjointness_and_maximality(self):
        # The positive at 0 must pair with 2 to leave 4 for the positive at 3.
        values = np.array(
            [[4.0, 0, 3, 2], [1.0, 1, 1, 1], [0.0, 2, 3, 1], [0.0, 2, 3, 3]]
        )
        labels = np.tile([False, True, True, False], (4, 1))
        np.testing.assert_array_equal(checker._violations(values, labels), [2, 2, 0, 1])

    def test_every_extremum_and_invalid_budget_are_checked(self):
        scores, goal, truth, expected = toy()
        for index in np.ndindex(expected.shape):
            changed = expected.copy()
            changed[index] += 1
            with self.subTest(index=index), self.assertRaises(ValueError):
                checker.audit(scores, goal, truth, changed)

    def test_independent_bounds_used_for_both_targets(self):
        args = tuple(x[1:2] for x in toy())
        # All five independent checks must be active, including the cost of
        # retaining the past when the new labels alone are perfectly separable.
        expected = [0, 0, 2, 0, 0]
        for wrong in range(5):
            counts = [np.array([x + int(i == wrong)]) for i, x in enumerate(expected)]
            with (
                self.subTest(wrong=wrong),
                patch.object(checker, "_violations", side_effect=counts),
                self.assertRaisesRegex(ValueError, "disjoint"),
            ):
                checker.audit(*args)

    def test_shapes_dtypes_and_finite_scores(self):
        args = toy()
        for i, (x, dtype) in enumerate(
            zip(args, (np.float32, np.int8, np.int8, np.int32), strict=True)
        ):
            for bad in (None, x.astype(dtype), x[:-1], x[..., 0], x[:, :-1]):
                with self.subTest(i=i), self.assertRaises(ValueError):
                    checker.audit(*args[:i], bad, *args[i + 1 :])
        for value in (np.nan, np.inf, -np.inf):
            scores = args[0].copy()
            scores[0, 0] = value
            with self.assertRaises(ValueError):
                checker.audit(scores, *args[1:])
