"""Exact paired-gain counts on invented binary32 endpoints."""

import json
import unittest
from fractions import Fraction
from itertools import combinations_with_replacement, pairwise, product

import numpy as np
from rtm_repair_memodaydory_gain import bounds


def brute(scores, yes):
    # Express every binary32 value in units of its smallest positive subnormal.
    # Python integers keep this exact even when the two endpoints differ greatly.
    rows = [(int(float(x) * 2**149), int(float(y) * 2**149)) for x, y in scores]
    cuts = {Fraction(0), Fraction(1)}
    for x, y in rows:
        if x != y:
            for t in (Fraction(-2 * x, x - y), Fraction(2 * y, x - y)):
                if 0 < t < 1:
                    cuts.add(t)
    edges = sorted(cuts)
    # Test every equality separately from each intervening open interval.
    grid = sorted(cuts | {(a + b) / 2 for a, b in pairwise(edges)})
    gaps = sorted({abs(x - y) for x, y in rows})
    index = [gaps.index(abs(x - y)) for x, y in rows]
    counts = []
    for (x, y), (a, b) in zip(rows, yes.tolist(), strict=True):
        row = []
        for g in grid:
            shift = g.numerator * (x - y)
            left = 2 * g.denominator * x + shift
            right = 2 * g.denominator * y - shift
            row.append(int((left > 0) == a) + int((right > 0) == b))
        counts.append(row)
    totals = list(map(sum, zip(*counts, strict=True)))
    # Enumerate all nondecreasing choices on distinct absolute gaps.
    assignments = combinations_with_replacement(range(len(grid)), len(gaps))
    return {
        "zero": totals[0],
        "constant": max(totals),
        "monotone": max(
            sum(row[choice[i]] for row, i in zip(counts, index, strict=True))
            for choice in assignments
        ),
        "free": sum(map(max, counts)),
    }


def inputs(pairs, labels):
    return np.array(pairs, dtype=np.float32), np.array(labels, dtype=bool)


class Gain(unittest.TestCase):
    def assertCounts(self, data, expected=None):
        s, yes = data
        result = bounds(s, yes)
        json.dumps(result, allow_nan=False)
        want = brute(s, yes)
        if expected is not None:
            self.assertEqual(tuple(want.values()), expected)
        for k, v in want.items():
            self.assertIs(type(result[k]), int)
            self.assertEqual(result[k], v)
        return want

    def test_equality_can_be_the_unique_optimum(self):
        # The first pair wants g >= 1/2, the second wants g <= 1/2.
        self.assertCounts(inputs([[5, 1], [-1, -5]], [[1, 0], [0, 0]]), (3, 4, 4, 4))
        # One needs g=1, the other needs g>1 and is unreachable.
        self.assertCounts(inputs([[3, 1], [-1, -3]], [[1, 0], [1, 0]]), (2, 3, 3, 3))
        # A strict open interval between two exact breakpoints.
        self.assertCounts(inputs([[-1, -7], [7, 2]], [[1, 0], [1, 1]]), (3, 4, 4, 4))

    def test_zero_and_subnormals(self):
        tiny = float(np.nextafter(np.float32(0), np.float32(1)))
        # Even half a subnormal is positive in the exact affine formula.
        self.assertCounts(
            inputs([[0, -0.0], [0, -tiny], [tiny, tiny]], [[0, 0], [1, 0], [1, 1]]),
            (5, 6, 6, 6),
        )
        self.assertCounts(
            inputs([[-tiny, -5 * tiny], [5 * tiny, tiny]], [[1, 0], [1, 0]]),
            (2, 4, 4, 4),
        )
        huge = float(np.finfo(np.float32).max)
        # Only a gain strictly between zero and 2*tiny/(huge-tiny) works.
        self.assertCounts(
            inputs([[0, -tiny], [huge, tiny]], [[1, 0], [1, 1]]), (3, 4, 4, 4)
        )
        self.assertCounts(
            inputs([[huge, -huge], [tiny, huge], [0, -tiny]], [[1, 0], [0, 1], [1, 0]]),
            (4, 6, 6, 6),
        )

    def test_gap_order_and_equal_gap_constraint(self):
        # Positive-pair first endpoint stays positive. The second switches
        # to negative at 1/2. The smaller gap can keep it positive first.
        self.assertCounts(inputs([[5, 1], [10, 2]], [[1, 1], [1, 0]]), (3, 3, 4, 4))
        # Requiring the larger gain at the smaller gap violates monotonicity.
        self.assertCounts(inputs([[10, 2], [5, 1]], [[1, 1], [1, 0]]), (3, 3, 3, 4))
        # Equal absolute gaps must share the gain even in opposite directions.
        self.assertCounts(inputs([[5, 1], [1, 5]], [[1, 1], [0, 1]]), (3, 3, 3, 4))

    def test_small_exhaustive_labels_and_symmetry(self):
        pairs = [[-1, -6], [8, 2], [1, 5]]
        for bits in product((False, True), repeat=6):
            s, yes = inputs(pairs, np.reshape(bits, (3, 2)))
            with self.subTest(bits=bits):
                r = self.assertCounts((s, yes))
                self.assertCounts((s[::-1, ::-1], yes[::-1, ::-1]), tuple(r.values()))
                self.assertCounts((s[[1, 0, 2]], yes[[1, 0, 2]]), tuple(r.values()))
        # A single scale factor leaves every threshold and gap order intact.
        for exponent in (-149, -44, 0, 80):
            self.assertCounts((np.ldexp(s, exponent), yes), tuple(r.values()))

    def test_size_limits_and_malformed_inputs(self):
        s = np.zeros((32, 2), np.float32)
        yes = np.zeros_like(s, dtype=bool)
        self.assertCounts((s, yes), (64, 64, 64, 64))
        self.assertCounts((s[:1], yes[:1]), (2, 2, 2, 2))
        for score, labels in (
            (s[:0], yes[:0]),
            (np.vstack([s, s[:1]]), np.vstack([yes, yes[:1]])),
            (s[:, 0], yes[:, 0]),
            (s[:, :1], yes[:, :1]),
            (s, yes[:-1]),
            (s.astype(np.float64), yes),
            (s, yes.astype(np.int8)),
            (s + np.nan, yes),
            (s + np.inf, yes),
        ):
            with self.assertRaises(ValueError):
                bounds(score, labels)
