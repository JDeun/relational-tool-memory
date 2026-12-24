"""Endpoint, support and exact-boundary tests for Dory batch costs."""

import unittest

import numpy as np
from rtm_repair_memodaydory_load import evaluate, limits
from rtm_repair_memodaydory_loadcheck import verify


class LoadTest(unittest.TestCase):
    def test_both_ends_pass_but_center_fails(self):
        rows = [(1, 5, 1, 1, 4, 1), (4, 5, 1, 1, 1, 1)] * 4
        for bp in (0, 8000, 10000):
            status, w = evaluate(rows, bp)
            self.assertEqual(status, (True, True, False, True))
            self.assertEqual(status, verify(rows, bp))
            self.assertIsNotNone(w)
            if bp:
                self.assertEqual(w, [0, 1, 1, 2])
        self.assertIsNone(limits(rows)["maxBasisPoints"]["cost"])

    def test_support_and_zero_hits(self):
        data = [(20, 0, 2, 20, 0, 1), (20, 1, 2, 20, 1, 2)]
        self.assertEqual(
            limits(data)["maxBasisPoints"],
            {"positive": 9999, "accuracy": None, "cost": 9999, "peak": 9999},
        )
        self.assertEqual(limits(data)["firstCostFailure"]["bp"], 10000)

    def test_strict_accuracy_and_time_equality(self):
        # Average advantage is one hit, worst case loses one.
        rows = [(1, 6, 10, 4, 3, 10), (1, 2, 10, 4, 3, 10)]
        self.assertEqual(limits(rows)["maxBasisPoints"]["accuracy"], 4999)
        rows = [(21, 4, 21, 20, 4, 20)] * 2
        self.assertEqual(limits(rows)["maxBasisPoints"]["cost"], 10000)
        self.assertIsNone(limits(rows)["firstCostFailure"])
        self.assertFalse(
            evaluate([(21 * 10**36 + 1, 4, 21, 20 * 10**36, 4, 20)] * 2, 0)[0][2]
        )

    def test_scale_and_permutation(self):
        rng = np.random.default_rng(42)
        for n in range(2, 9):
            rows = rng.integers(
                [1, 0, 1, 1, 0, 1], [100, 9, 100, 100, 9, 100], size=(n, 6)
            )
            for bp in (0, 1, 9999, 10000, 1234):
                result = evaluate(rows, bp)[0]
                self.assertEqual(result, verify(rows, bp))
                self.assertEqual(
                    result, evaluate(rows[::-1] * [7, 1, 11, 7, 1, 11], bp)[0]
                )

    def test_invalid(self):
        r = (1, 1, 1, 1, 1, 1)
        for b in (-1, 10001, True, 0.5):
            with self.assertRaises((ValueError, TypeError)):
                evaluate([r, r], b)
        for data in ([r], [r] * 9, [r, r[:-1]], [r, (0, *r[1:])], [r, (1, 9, *r[2:])]):
            with self.assertRaises(ValueError):
                evaluate(data, 0)
