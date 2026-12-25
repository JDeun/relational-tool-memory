"""Hand-counted constant-offset bounds for small, independent score rows."""

import unittest

import numpy as np
from rtm_repair_memodaydory_offset import bounds


def inputs(scores, goal, truth):
    return (
        np.asarray(scores, dtype=np.float64),
        np.asarray(goal, dtype=bool),
        np.asarray(truth, dtype=bool),
    )


class OffsetBounds(unittest.TestCase):
    def check(self, args, expected):
        saved = tuple(x.copy() for x in args)
        actual = bounds(*args)
        self.assertIsInstance(actual, np.ndarray)
        self.assertEqual(actual.dtype, np.dtype(np.int64))
        np.testing.assert_array_equal(actual, np.array(expected, dtype=np.int64))
        for x, original in zip(args, saved, strict=True):
            np.testing.assert_array_equal(x, original)
        return actual

    def test_signed_zero_does_not_split_ties_or_relax_impossible_history(self):
        args = inputs(
            [[0.0, -0.0, -0.0, 0.0]] * 3,
            [[1, 0, 1, 1], [1, 1, 0, 0], [0, 0, 0, 1]],
            [[0, 0], [1, 0], [1, 1]],
        )
        # With a single score only the two constant predictions are possible.
        # The first history necessarily incurs one error, never zero or two.
        self.check(
            args,
            [
                [[-1] * 4, [0, 2, 0, 2], [0, 2, 0, 2]],
                [[2, 2, 1, 1], [2, 2, 1, 1], [0, 2, 1, 1]],
                [[1, 1, 2, 2], [1, 1, 2, 2], [1, 1, 0, 2]],
            ],
        )

    def test_adjacent_floats_and_both_outer_cuts(self):
        # The prior score itself is a valid threshold. There is no float
        # strictly between that threshold and its adjacent higher score.
        tiny = np.nextafter(0.0, 1.0)
        top = np.finfo(np.float64).max
        args = inputs(
            [
                [0, tiny, -tiny],
                [1, np.nextafter(1.0, 2.0), np.nextafter(1.0, 0.0)],
                [0, top, -top],
            ],
            [[0, 1, 0]] * 3,
            [[1, 1]] * 3,
        )
        self.check(args, [[[0, 1, 1, 2], [0, 1, 0, 2]]] * 3)

    def test_cross_period_ties_and_distinct_optimizers(self):
        # New positives arrive at 4, 3, 2, 1. The second and fourth flips
        # each cost one prior mistake. Respect the same threshold throughout.
        args = inputs(
            [[3, 1, 4, 3, 2, 1]],
            [[0, 0, 1, 1, 1, 1]],
            [[0, 0, 0, 0]],
        )
        # At k=2, d and e can each attain zero, but d+e is always four.
        self.check(args, [[[3, 4, 0, 1], [1, 4, 0, 3], [0, 4, 0, 4]]])

    def test_permutations_and_nested_feasible_sets(self):
        scores, goal, truth = inputs(
            [[3, 1, 4, 3, 2, 1], [5, 2, 6, 2, 0, -4]],
            [[0, 0, 1, 1, 1, 1], [0, 1, 1, 1, 0, 1]],
            [[0, 0, 0, 0], [0, 1, 1, 0]],
        )
        actual = self.check(
            (scores, goal, truth),
            [
                [[3, 4, 0, 1], [1, 4, 0, 3], [0, 4, 0, 4]],
                [[-1] * 4, [1, 3, 1, 3], [1, 3, 1, 3]],
            ],
        )
        order = [1, 0, 4, 2, 5, 3]
        permuted = bounds(
            scores[::-1, order], goal[::-1, order], truth[::-1, [2, 0, 3, 1]]
        )
        np.testing.assert_array_equal(permuted, actual[::-1])
        for row in actual:
            ok = row[:, 0] >= 0
            self.assertTrue(np.all(ok[1:] >= ok[:-1]))
            change = np.diff(row[ok], axis=0)
            self.assertTrue(np.all(change[:, ::2] <= 0))
            self.assertTrue(np.all(change[:, 1::2] >= 0))

    def test_invalid_batch_history_or_new_shapes(self):
        s, g, t = inputs([[1, 2, 3]], [[1, 0, 1]], [[0, 0]])
        for args in (
            (s[:0], g[:0], t[:0]),
            (s[:, :2], g[:, :2], t),
            (s[:, :1], g[:, :1], t),
            (s, g, t[:, :0]),
            (s, g[:, :-1], t),
            (s, g, np.repeat(t, 2, axis=0)),
            (s, np.repeat(g, 2, axis=0), t),
            (s[0], g, t),
            (s, g[0], t),
            (s, g, t[0]),
            (s, g, t[:, :, None]),
        ):
            with (
                self.subTest(shapes=[x.shape for x in args]),
                self.assertRaises(ValueError),
            ):
                bounds(*args)

    def test_dtypes_and_nonfinite_scores(self):
        s, g, t = inputs([[1, 2, 3]], [[1, 0, 1]], [[0, 0]])
        for args in (
            (s.astype(np.float32), g, t),
            (s.astype(np.int64), g, t),
            (s, g.astype(np.uint8), t),
            (s, g, t.astype(np.float64)),
        ):
            with (
                self.subTest(dtypes=[x.dtype for x in args]),
                self.assertRaises(ValueError),
            ):
                bounds(*args)
        for col, value in ((0, np.nan), (1, np.inf), (2, -np.inf)):
            invalid = s.copy()
            invalid[0, col] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                bounds(invalid, g, t)
