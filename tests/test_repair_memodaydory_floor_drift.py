"""Exact brute-force drift checks on artificial batch schedules."""

import json
import unittest
from fractions import Fraction
from itertools import product

import numpy as np
from rtm_repair_memodaydory_floor_drift import drift


def example():
    rng = np.random.default_rng(7021)
    ns = rng.integers(1, 20000, (3, 10, 8), dtype=np.int64)
    order = np.array(
        [[rng.permutation(10) for _ in range(8)] for _ in range(3)], np.int64
    )
    return ns, order


def extrema(ns, order, control):
    # Construct a centered linear profile across all ten execution slots,
    # then apply each of the 256 choices of increasing/decreasing directions.
    offsets = []
    for batch, schedule in enumerate(order.tolist()):
        mean = Fraction(sum(map(int, ns[:, batch])), 10)
        profile = {
            arm: mean * (Fraction(slot, 9) - Fraction(1, 2))
            for slot, arm in enumerate(schedule)
        }
        offsets.append(profile[2] - profile[control])
    perturbations = [
        sum(
            direction * offset for direction, offset in zip(signs, offsets, strict=True)
        )
        for signs in product((-1, 1), repeat=8)
    ]
    return min(perturbations), max(perturbations)


class FloorDrift(unittest.TestCase):
    def test_all_batch_slope_choices(self):
        ns, order = example()
        report = drift(ns, order)
        self.assertEqual(json.loads(json.dumps(report)), report)
        self.assertEqual(report["candidate"], 2)
        self.assertEqual(report["controls"], [0, 3, 4, 7, 8])
        self.assertEqual(report["slopeDenominator"], 90)
        self.assertEqual(len(report["repeats"]), 3)
        for i, repeat in enumerate(report["repeats"]):
            self.assertEqual(set(repeat), {"0", "3", "4", "7", "8"})
            for name, values in repeat.items():
                control = int(name)
                lo, hi = extrema(ns[i], order[i], control)
                difference = sum(
                    int(ns[i, 2, b]) - int(ns[i, control, b]) for b in range(8)
                )
                self.assertEqual(values["differenceNs"], difference)
                self.assertEqual(lo, -hi)
                self.assertEqual(values["slopeNumerator"], hi * 90)
                self.assertEqual(Fraction(*values["tieFraction"]), abs(difference) / hi)
                for p in (1, 5):
                    limits = (difference + x * Fraction(p, 100) for x in (lo, hi))
                    signs = [(x > 0) - (x < 0) for x in limits]
                    self.assertEqual(values[f"signs{p}pct"], signs)

    def test_exact_one_and_five_percent_boundaries_and_tie(self):
        ns = np.full((3, 10, 8), 1000, np.int64)
        order = np.tile(np.array([0, 1, 3, 4, 5, 6, 7, 8, 9, 2], np.int64), (3, 8, 1))
        # The candidate alternates between the first and last slots.
        order[:, 1::2] = order[:, 1::2, ::-1].copy()
        ns[0, 2] += 5
        ns[0, 0] -= 5
        ns[1, 2] -= 25
        ns[1, 0] += 25
        a, b, tie = [r["0"] for r in drift(ns, order)["repeats"]]
        self.assertEqual(a["tieFraction"], [1, 100])
        self.assertEqual(a["signs1pct"], [0, 1])
        self.assertEqual(a["signs5pct"], [-1, 1])
        self.assertEqual(b["tieFraction"], [1, 20])
        self.assertEqual(b["signs1pct"], [-1, -1])
        self.assertEqual(b["signs5pct"], [-1, 0])
        self.assertEqual(tie["tieFraction"], [0, 1])
        self.assertEqual(tie["signs1pct"], [-1, 1])
        self.assertEqual(tie["signs5pct"], [-1, 1])

    def test_integer_overflow_and_schedule_reversal(self):
        largest = int(np.iinfo(np.int64).max)
        ns = np.full((3, 10, 8), largest, np.int64)
        ns[:, 0] = 1
        order = np.tile(np.arange(10, dtype=np.int64), (3, 8, 1))
        result = drift(ns, order)
        self.assertEqual(drift(ns, order[:, :, ::-1]), result)
        measured = result["repeats"][0]["0"]
        self.assertEqual(measured["differenceNs"], 8 * (largest - 1))
        self.assertEqual(measured["slopeNumerator"], 16 * (9 * largest + 1))
        self.assertEqual(measured["signs5pct"], [1, 1])

    def test_bad_schedules_and_measurements(self):
        ns, order = example()
        for i, arr in enumerate((ns, order)):
            for bad in (
                None,
                arr.tolist(),
                arr[:-1],
                arr.transpose(0, 2, 1),
                arr.astype(float),
                arr.astype(np.uint64),
            ):
                args = [ns, order]
                args[i] = bad
                with self.subTest(i=i), self.assertRaises(ValueError):
                    drift(*args)
        for value in (0, -1):
            bad = ns.copy()
            bad[-1, -1, -1] = value
            with self.assertRaises(ValueError):
                drift(bad, order)
        for value in (-1, 10, order[-1, -1, 0]):
            bad = order.copy()
            bad[-1, -1, -1] = value
            with self.assertRaises(ValueError):
                drift(ns, bad)
