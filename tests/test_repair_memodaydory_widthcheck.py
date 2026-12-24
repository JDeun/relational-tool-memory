"""Synthetic partition enumeration and closed-form occupancy checks."""

import unittest
from fractions import Fraction
from itertools import combinations

from rtm_repair_memodaydory_widthcheck import verify


def exhaustive(before, after, power):
    # Each unordered partition has one batch containing row zero.
    def cost(values, group):
        return max(values[i] for i in group) ** power

    deltas = []
    for rest in combinations(range(1, 8), 3):
        left = (0, *rest)
        right = set(range(8)).difference(left)
        deltas.append(sum(cost(after, g) - cost(before, g) for g in (left, right)))
    mean = Fraction(sum(deltas), len(deltas))
    return mean, sum((x - mean) ** 2 for x in deltas) / len(deltas)


class WidthCheck(unittest.TestCase):
    def test_all_partitions_of_eight(self):
        huge = 10**40
        for before, after in (
            ((1,) * 8, (1,) * 8),
            ((5,) * 8, (3,) * 8),
            ((8, 4, 7, 2, 1, 2, 6, 8), (3, 2, 3, 9, 3, 2, 1, 9)),
            (tuple(range(1, 9)), tuple(range(8, 0, -1))),
            ((huge, 1, 1, 9, 2, 8, 3, 7), (3, 1, huge - 1, 7, huge, 1, 6, 1)),
        ):
            for power in (1, 2):
                result = verify(before, after, power)
                self.assertIsInstance(result, tuple)
                self.assertTrue(all(type(x) is Fraction for x in result))
                self.assertEqual(result, exhaustive(before, after, power))

    def test_two_large_rows_in_thirty_two(self):
        # Two long rows occupy two batches unless they land together.
        p = Fraction(3, 31)
        before = (2,) * 32
        after = (9, 9) + (2,) * 30
        for power in (1, 2):
            gap = 9**power - 2**power
            self.assertEqual(
                verify(before, after, power),
                ((2 - p) * gap, p * (1 - p) * gap**2),
            )

    def test_matching_marginals_preserve_pair_dependence(self):
        # With identical length histograms, the mean is zero. The variance
        # depends on whether the two pairs of exceptional rows share a row.
        before = (7, 7) + (1,) * 30
        p = Fraction(3, 31)
        for after, second_given_first in (
            (before, Fraction(1)),
            ((7, 1, 7) + (1,) * 29, Fraction(2, 30)),
            # After fixing a pair in one batch, the remaining capacities
            # are 2, 4, 4, 4, 4, 4, 4, 4.
            ((1, 1, 7, 7) + (1,) * 28, Fraction(2 * 1 + 7 * 4 * 3, 30 * 29)),
        ):
            for power in (1, 2):
                variance = 2 * p * (1 - second_given_first) * (7**power - 1) ** 2
                self.assertEqual(verify(before, after, power), (0, variance))

    def test_permutation_and_reversal(self):
        before = tuple(range(1, 33))
        after = tuple((7 * i) % 19 + 3 for i in before)
        for power in (1, 2):
            mean, variance = verify(before, after, power)
            self.assertGreater(variance, 0)
            self.assertEqual(verify(after, before, power), (-mean, variance))
            self.assertEqual(verify(before[::-1], after[::-1], power), (mean, variance))
        self.assertEqual(verify(before, tuple(x + 3 for x in before), 1), (24, 0))

    def test_reject_invalid_inputs(self):
        valid = (1,) * 8
        for bad in (
            (),
            valid[:4],
            valid * 2,
            valid * 4,
            None,
            list(valid),
            *((x,) + valid[1:] for x in (False, True, -1, 0, 1.0, "1", None)),
        ):
            with self.assertRaises(ValueError):
                verify(bad, valid, 1)
            with self.assertRaises(ValueError):
                verify(valid, bad, 1)
        for power in (0, 3, True, 1.0, None):
            with self.assertRaises(ValueError):
                verify(valid, valid, power)
