"""Synthetic exact checks for paired scenario sign flips."""

import json
import unittest
from itertools import product

import numpy as np
from rtm_repair_memodaydory_cluster import compare


class Cluster(unittest.TestCase):
    def test_against_exhaustive_sign_flips(self):
        for values in (
            (0,),
            (8,),
            (-8,),
            (3, -3),
            (0, 0, 1, -2, 5),
            (7, -8, 4, 0, 7, 3, -4, 1),
        ):
            with self.subTest(values=values):
                n = len(values)
                observed = sum(values)
                tail = 0
                for flips in product((-1, 1), repeat=n):
                    score = sum(f * x for f, x in zip(flips, values, strict=True))
                    tail += abs(score) >= abs(observed)
                omitted = [sum(values[:i] + values[i + 1 :]) for i in range(n)]
                result = json.loads(
                    json.dumps(compare(np.array(values, dtype=np.int16)))
                )
                self.assertEqual(
                    result,
                    {
                        "net": observed,
                        "wins": sum(x > 0 for x in values),
                        "ties": values.count(0),
                        "losses": sum(x < 0 for x in values),
                        "leaveOne": [min(omitted), max(omitted)],
                        "numerator": tail,
                        "denominator": 2**n,
                    },
                )

    def test_zeros_keep_raw_multiplicity_and_inclusive_tail(self):
        result = compare(np.array([2, 2, 2, 0, 0]))
        self.assertEqual((result["numerator"], result["denominator"]), (8, 32))
        zeros = compare(np.zeros(24, np.int8))
        self.assertEqual(zeros["numerator"], 2**24)
        self.assertEqual(zeros["denominator"], 2**24)
        self.assertEqual(zeros["leaveOne"], [0, 0])

    def test_boundary_does_not_overflow_input_dtype(self):
        for sign in (1, -1):
            result = compare(np.full(24, sign * 8, dtype=np.int8))
            self.assertEqual(result["net"], sign * 192)
            self.assertEqual(result["leaveOne"], [sign * 184] * 2)
            self.assertEqual(result["numerator"], 2)
            self.assertEqual(result["denominator"], 2**24)

    def test_reject_unpaired_or_invalid_counts(self):
        for invalid in (
            [1, 0],
            np.array(1),
            np.zeros((2, 1), dtype=int),
            np.zeros(0, dtype=int),
            np.zeros(25, dtype=int),
            np.array([1.0]),
            np.array([True]),
            np.array([1], dtype=np.uint8),
            np.ma.array([1, 0], mask=[False, True]),
            np.array([-9, 1]),
            np.array([9]),
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                compare(invalid)
