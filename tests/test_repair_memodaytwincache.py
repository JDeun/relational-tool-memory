"""Finite, synthetic checks for the eight-read twin-cache benchmark."""

import unittest
from fractions import Fraction
from itertools import product
from math import prod
from unittest.mock import patch

import rtm_repair_memodaytwincache_exact as exact

START = (0, 0, 0, 0, 0)
FIXED = ("fresh", "pairs", "uniform", "conflicts")


def _fixed_value(sizes):
    """Sum over all ordered reply strings, without a count state or recursion."""
    # Both regime probabilities are 1/2. Compute unnormalized masses with
    # denominator 32 per hidden site change or cache error.
    total = 0
    for bits in product((0, 1), repeat=sum(sizes)):
        replies = iter(bits)
        ones = [sum(next(replies) for _ in range(n)) for n in sizes]
        unseen = 0
        margins = [[0, 0] for _ in sizes]
        for change, error in ((1, 12), (12, 1)):
            sites = [
                (
                    (32 - change) * error**r * (32 - error) ** (n - r),
                    change * (32 - error) ** r * error ** (n - r),
                )
                for n, r in zip(sizes, ones, strict=True)
            ]
            mass = prod(map(sum, sites))
            # Change is less likely than persistence in both regimes.
            unseen += mass * (32 - change)
            for margin, joint in zip(margins, sites, strict=True):
                other = mass // sum(joint)
                for side in (0, 1):
                    margin[side] += other * joint[side]
        total += (32 - len(sizes)) * unseen + 32 * sum(map(max, margins))
    return Fraction(total, 2 * 32 ** (1 + len(sizes) + sum(sizes)))


class TwinCache(unittest.TestCase):
    def test_first_cache_cannot_distinguish_the_regimes(self):
        expected = Fraction(13, 64), Fraction(3, 158), Fraction(1, 2)
        for n in range(9):
            for zeros in range(n + 1):
                state = (zeros, n - zeros, 0, 0, 0)
                self.assertEqual(exact.belief(state)[:3], expected)
                self.assertEqual(exact.belief(state, shared=True)[:3], expected)
        self.assertEqual(exact.value("fresh"), Fraction(51, 2))

    def test_independent_fixed_rules_match_ordered_transcript_enumeration(self):
        self.assertEqual(exact.value("pairs"), _fixed_value((2, 2, 2, 2)))
        # A uniform subset of two out of six has the same expected reward as
        # assigning two repeats before observing any answers.
        self.assertEqual(exact.value("uniform"), _fixed_value((2, 2, 1, 1, 1, 1)))

    def test_dp_bounded_by_perfect_replies_at_eight_sites(self):
        optimum, action = exact.best(START)
        self.assertIsInstance(optimum, Fraction)
        self.assertEqual(action, 0)
        self.assertEqual(exact.value("dp"), optimum)
        for policy in FIXED:
            self.assertLessEqual(exact.value(policy), optimum)
        # Even knowing the regime, the best prediction at unvisited sites is
        # persistence. At least 24 sites remain unvisited in every transcript.
        self.assertLessEqual(optimum, 8 + 24 * Fraction(51, 64))
        self.assertEqual(exact.best((0, 0, 0, 4, 0))[1], -1)

    def test_shared_repeats_carry_no_new_information(self):
        ceiling = Fraction(51, 2)
        self.assertEqual(exact.best(START, shared=True), (ceiling, 0))
        # Fresh and repeat are exactly tied. Prefer a fresh site.
        self.assertEqual(exact.best((3, 4, 0, 0, 0), shared=True)[1], 0)
        for policy in (*FIXED, "dp"):
            self.assertEqual(exact.value(policy, shared=True), ceiling)
            # Under shared errors all first-response conflicts are true ties.
            # The mismatched reader still keeps unseen and agreeing sites.
            self.assertEqual(
                exact.value(policy, shared=True, assume_shared=False), ceiling
            )
        # Treating a duplicated one as independent can change the posterior
        # even when the actual shared-error posterior on this site is 1/2.
        two = (0, 0, 0, 0, 1)
        self.assertEqual(exact.belief(two, shared=True)[5], Fraction(1, 2))
        self.assertGreater(exact.belief(two)[5], Fraction(1, 2))

    def test_estimated_tie_keeps_old_under_misspecification(self):
        # Isolate the decision rule from the particular symmetric priors.
        actual = (Fraction(1, 4),) * 6
        assumed = (Fraction(1, 2),) * 6
        with patch.object(exact, "belief", side_effect=[actual, assumed]):
            self.assertEqual(exact._reward((4, 4, 0, 0, 0), True, False), 24)

    def test_unreachable_or_invalid_states(self):
        for state in ((-1, 0, 0, 0, 0), (0, 0, 0, 0, 5), (1, 2)):
            with self.assertRaises(ValueError):
                exact.best(state)
        with self.assertRaises(ValueError):
            exact.belief((0, 0, 0, 1, 0), shared=True)
        with self.assertRaises(ValueError):
            exact.value("unknown")
