"""Synthetic exact paired-score checks. Exhaustive search is limited to tiny grids."""

import json
import unittest
from fractions import Fraction
from itertools import combinations_with_replacement, pairwise

import numpy as np
from rtm_repair_memodaydory_gaincheck import check


def _brute(scores, yes):
    rows = [tuple(Fraction(float(z)) for z in row) for row in scores]
    gaps = sorted({abs(x - y) for x, y in rows})
    group = [gaps.index(abs(x - y)) for x, y in rows]
    cuts = {Fraction(0), Fraction(1)}
    for x, y in rows:
        if x != y:
            for root in (2 * x / (y - x), 2 * y / (x - y)):
                if 0 < root < 1:
                    cuts.add(root)
    marks = sorted(cuts)
    grid = sorted(cuts | {(a + b) / 2 for a, b in pairwise(marks)})

    def hits(i, g):
        a, b = rows[i]
        change = g * (a - b) / 2
        return sum(
            (z > 0) == bool(label)
            for z, label in zip((a + change, b - change), yes[i], strict=True)
        )

    table = [[hits(i, g) for g in grid] for i in range(len(rows))]
    choices = range(len(grid))
    return {
        "zero": sum(row[0] for row in table),
        "constant": max(sum(row[j] for row in table) for j in choices),
        "monotone": max(
            sum(row[js[i]] for row, i in zip(table, group, strict=True))
            for js in combinations_with_replacement(choices, len(gaps))
        ),
        "free": sum(max(row) for row in table),
    }


class GainCheck(unittest.TestCase):
    def test_matching_and_gap_order(self):
        s = np.array([[-0.5, -2.5], [-1, -5], [-1.5, -7.5], [-2, -10]], np.float32)
        y = np.array([[0, 0], [1, 0], [1, 0], [0, 0]], bool)
        expected = {"zero": 6, "constant": 6, "monotone": 7, "free": 8}
        self.assertEqual(json.loads(json.dumps(check(s, y))), expected)
        self.assertEqual(check(s[::-1, ::-1], y[::-1, ::-1]), expected)
        # The first gain can force either loss. The second only forces
        # the first loss, requiring the earlier match to be reassigned.
        s = np.array(
            [[-0.75, -2.75], [-0.5, -4.5], [-0.375, -6.375], [-2, -10]], np.float32
        )
        y = np.array([[1, 0], [1, 0], [0, 0], [0, 0]], bool)
        self.assertEqual(check(s, y), {**expected, "monotone": 6})

    def test_strict_and_closed_events_at_same_root(self):
        s = np.array([[1, 5], [-1, -5]], np.float32)
        # At g=1/2 both first scores are exactly zero.
        y = np.array([[0, 1], [0, 0]], bool)
        self.assertEqual(
            check(s, y), {"zero": 3, "constant": 4, "monotone": 4, "free": 4}
        )
        y[:, 0] = True
        self.assertEqual(
            check(s, y), {"zero": 3, "constant": 3, "monotone": 3, "free": 4}
        )

    def test_endpoints_equal_scores_and_subnormals(self):
        tiny = float(np.finfo(np.float32).smallest_subnormal)
        huge = float(np.finfo(np.float32).max)
        for row, labels, baseline, best in (
            ([0, -1], [1, 0], 1, 2),
            ([0, 1], [1, 1], 1, 1),
            ([1, 3], [0, 1], 1, 2),
            ([-1, -3], [1, 0], 1, 1),
            ([-0.0, 0.0], [0, 0], 2, 2),
            ([tiny, tiny], [0, 0], 0, 0),
            ([-tiny, -4 * tiny], [1, 0], 1, 2),
            ([tiny, huge], [0, 1], 1, 2),
            ([huge, -huge], [0, 1], 0, 0),
        ):
            with self.subTest(row=row):
                s = np.array([row], np.float32)
                y = np.array([labels], bool)
                self.assertEqual(
                    check(s, y),
                    {
                        "zero": baseline,
                        "constant": best,
                        "monotone": best,
                        "free": best,
                    },
                )

    def test_tiny_exhaustive_replay(self):
        rng = np.random.default_rng(47202)
        for n in range(1, 6):
            for _ in range(24):
                s = rng.integers(-8, 9, (n, 2)).astype(np.float32)
                y = rng.integers(0, 2, s.shape).astype(bool)
                self.assertEqual(check(s, y), _brute(s, y))
        # The sole profitable constant may lie in a microscopic interval.
        small = float(np.finfo(np.float32).smallest_subnormal)
        large = float(np.finfo(np.float32).max)
        s = np.array([[-small, -large], [-2 * small, -large]], np.float32)
        y = np.array([[1, 0], [0, 0]], bool)
        self.assertEqual(check(s, y), _brute(s, y))

    def test_size_and_types(self):
        s = np.zeros((32, 2), np.float32)
        y = np.zeros_like(s, bool)
        self.assertEqual(check(s, y)["free"], 64)
        for a, b in (
            (s[:0], y[:0]),
            (np.zeros((33, 2), np.float32), np.zeros((33, 2), bool)),
            (s.ravel(), y.ravel()),
            (s[:, :1], y[:, :1]),
            (s, y[:1]),
            (s, y.astype(np.int8)),
            (s.astype(np.float64), y),
            (s.tolist(), y),
            (np.full_like(s, np.inf), y),
            (np.full_like(s, np.nan), y),
        ):
            with self.assertRaises(ValueError):
                check(a, b)
