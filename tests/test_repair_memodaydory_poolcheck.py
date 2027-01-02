"""Focused synthetic witnesses for common-score bounds."""

import unittest

from rtm_repair_memodaydory_poolcheck import verify

YES = (1, 1)
NO = (0, 0)


class PoolCheck(unittest.TestCase):
    def test_forced_zero_and_mixed_targets(self):
        pairs = ((1, 2), (0, 0), (-4, 0), (-1, 2), (0, 3), (-2, -1))
        targets = (YES, YES, NO, (0, 1), (1, 0), YES)
        self.assertEqual(verify(pairs, targets), (6, 6, 6))
        self.assertEqual(verify(((0, 1),), (NO,)), (2, 2, 2))
        self.assertEqual(verify(((0, 1),), (YES,)), (2, 2, 2))

    def test_all_three_bounds_differ(self):
        pairs = ((-8, 2), (-4, 4), (-7, 3), (-8, 9))
        targets = (YES, YES, NO, NO)
        # Initially only the first positive forces either negative.
        # After scaling the second positive also forces the last negative.
        self.assertEqual(verify(pairs, targets), (8, 6, 4))
        swapped = tuple((hi, lo) for lo, hi in reversed(pairs))
        self.assertEqual(verify(swapped, targets[::-1]), (8, 6, 4))

    def test_augmenting_path_reassigns_first_negative(self):
        # The first positive has two choices. The second needs the first.
        pairs = ((-4, 1), (-1, 3), (0, 4), (-3, 2))
        self.assertEqual(verify(pairs, (YES, YES, NO, NO)), (8, 4, 4))

    def test_repeated_intervals_keep_multiplicity(self):
        pairs = ((-1, 1),) * 8
        targets = (YES,) * 3 + (NO,) * 4 + ((1, 0),)
        self.assertEqual(verify(pairs, targets), (15, 9, 9))

    def test_zero_lower_endpoints_and_positive_scaling(self):
        self.assertEqual(verify(((0, 5), (0, 1)), (YES, NO)), (4, 4, 2))
        self.assertEqual(verify(((0, 1), (-1, 5)), (YES, NO)), (4, 4, 4))
        self.assertEqual(verify(((-2, 4), (-3, 6)), (YES, NO)), (4, 4, 2))

    def test_exact_ratio_comparison(self):
        n = 10**80
        # Ratios differ by less than the precision of a float near one.
        a, b = (-n, n + 1), (-n - 1, n + 2)
        self.assertEqual(verify((a, b), (YES, NO)), (4, 4, 4))
        self.assertEqual(verify((b, a), (YES, NO)), (4, 4, 2))

    def test_invalid_inputs(self):
        valid = ((-1, 2),)
        for pairs, targets in (
            ((), ()),
            (valid * 9, (YES,) * 9),
            (valid, (YES, NO)),
            (list(valid), (YES,)),
            (valid, [YES]),
            (([0, 1],), (YES,)),
            (valid, ([1, 1],)),
            (((1,),), (NO,)),
            (valid, ((1, 1, 1),)),
            (((True, 0),), (NO,)),
            (valid, ((1, False),)),
            (((1.0, 2),), (YES,)),
            (valid, ((0.0, 1),)),
            (valid, ((0, 2),)),
            (valid, ((-1, 0),)),
        ):
            with (
                self.subTest(pairs=pairs, targets=targets),
                self.assertRaises(ValueError),
            ):
                verify(pairs, targets)
