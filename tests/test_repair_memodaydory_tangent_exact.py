"""Independent enumeration of small conditional sign-flip distributions."""

import json
import unittest
from itertools import combinations_with_replacement, product
from math import comb

import numpy as np
from rtm_repair_memodaydory_tangent_exact import exact


class TestTangentExact(unittest.TestCase):
    def test_all_small_histograms(self):
        for size in range(1, 7):
            for delta in combinations_with_replacement(range(-2, 3), size):
                weights = [abs(d) for d in delta if d]
                trial = sum(delta)
                hits = total = 0
                for signs in product((-1, 1), repeat=len(weights)):
                    shuffled = sum(
                        sign * w for sign, w in zip(signs, weights, strict=True)
                    )
                    hits += abs(shuffled) >= abs(trial)
                    total += 1
                expected = {
                    "counts": [delta.count(d) for d in range(-2, 3)],
                    "observed": trial,
                    "low": min(sum(delta[:i] + delta[i + 1 :]) for i in range(size)),
                    "numerator": str(hits),
                    "denominator": str(total),
                    "p": hits / total,
                }
                self.assertEqual(exact(np.array(delta, dtype=np.int8)), expected, delta)

    def test_zero_only_and_cancellation(self):
        self.assertEqual(
            exact(np.zeros(9, dtype=np.uint8)),
            {
                "counts": [0, 0, 9, 0, 0],
                "observed": 0,
                "low": 0,
                "numerator": "1",
                "denominator": "1",
                "p": 1.0,
            },
        )
        result = exact(np.array([2, -1, 0, -1]))
        self.assertEqual((result["numerator"], result["denominator"]), ("8", "8"))
        self.assertEqual(result["low"], -2)
        self.assertEqual(exact(np.array([-2, -1]))["low"], -2)

    def test_large_raw_fraction_and_order(self):
        sample = np.array([1] * 601 + [-1] * 599 + [0] * 5, dtype=np.int16)
        result = exact(sample)
        self.assertEqual(result, json.loads(json.dumps(result)))
        self.assertEqual(result, exact(sample[::-1]))
        self.assertEqual(result["numerator"], str((1 << 1200) - comb(1200, 600)))
        self.assertEqual(result["denominator"], str(1 << 1200))
        self.assertEqual(result["p"], 1 - comb(1200, 600) / (1 << 1200))
        positive = exact(np.array([1, 2] * 250, dtype=np.uint64))
        self.assertEqual(positive["numerator"], "2")
        self.assertEqual(positive["p"], 2.0**-499)

    def test_invalid_vectors(self):
        for bad in (
            None,
            [0],
            np.array(1),
            np.array([], dtype=int),
            np.array([[1]]),
            np.array([True]),
            np.array([1.0]),
            np.array([-3]),
            np.array([3]),
            np.array([2**64 - 1], dtype=np.uint64),
            np.array([0], dtype=object),
        ):
            with self.assertRaises(ValueError):
                exact(bad)
