"""Toy sign patterns for the common-offset diagnostic."""

import json
import unittest
from itertools import product

import numpy as np
from rtm_repair_memodaydory_shiftmatch import match


def brute(base, target, enable):
    def best(scores, labels):
        # Compare to the threshold itself to avoid cancellation in addition.
        thresholds = [float("-inf"), *map(float, scores.flat)]
        return min(
            sum(
                (float(x) > t) != bool(y)
                for x, y in zip(scores.flat, labels.flat, strict=True)
            )
            for t in thresholds
        )

    def fixed(shift):
        return sum(
            (
                float(np.float32(float(x) + float(np.float32(shift if active else 0))))
                > 0
            )
            != bool(y)
            for row, desired, active in zip(base, target, enable, strict=True)
            for x, y in zip(row, desired, strict=True)
        )

    off = int(((base[~enable] > 0) != target[~enable]).sum())
    order = sum(best(base[i], target[i]) for i in range(len(base)) if enable[i])
    return {
        "minimum": off + best(base[enable], target[enable]),
        "pairwise": off + order,
        "off": off,
        "order": order,
        "small": fixed(0.4),
        "large": fixed(0.8),
        "unchanged": fixed(0),
    }


class ShiftMatch(unittest.TestCase):
    def test_exhaustive_toy(self):
        base = np.array([[0, -0.0], [1, -1], [-1, 1]], np.float32)
        for wanted in product((False, True), repeat=6):
            target = np.array(wanted, bool).reshape(3, 2)
            for flags in product((False, True), repeat=3):
                enable = np.array(flags, bool)
                result = match(base, target, enable)
                self.assertEqual(result, brute(base, target, enable))
                json.dumps(result, allow_nan=False)

    def test_global_and_pairwise_differ(self):
        base = np.array([[-3, -3], [1, 1], [2, 2]], np.float32)
        target = np.array([[1, 1], [0, 0], [1, 0]], bool)
        out = match(base, target, np.array([1, 1, 0], bool))
        self.assertEqual((out["minimum"], out["pairwise"], out["off"]), (3, 1, 1))
        self.assertEqual(out["order"], 0)

    def test_rounding_boundaries(self):
        edge = np.array([-0.4, -0.8], np.float32)
        base = np.stack([edge, np.nextafter(edge, np.float32(0))])
        target = np.ones_like(base, bool)
        enable = np.ones(2, bool)
        out = match(base, target, enable)
        self.assertEqual(out, brute(base, target, enable))
        self.assertEqual((out["small"], out["large"]), (3, 1))

    def test_empty_and_extreme(self):
        base = np.array(
            [[-np.finfo(np.float32).max, np.finfo(np.float32).max]], np.float32
        )
        targets = np.ones((1, 2), bool)
        flags = np.ones(1, bool)
        for stop in (0, 1):
            out = match(base[:stop], targets[:stop], flags[:stop])
            self.assertEqual(out["minimum"], 0)
            self.assertEqual(out, brute(base[:stop], targets[:stop], flags[:stop]))

    def test_invalid(self):
        a = np.array([[0, 1]], np.float32)
        b = np.ones_like(a, bool)
        m = np.ones(1, bool)
        for values in (
            (a.tolist(), b, m),
            (a.astype(float), b, m),
            (a.ravel(), b, m),
            (a[:, :1], b[:, :1], m),
            (a + np.float32(np.inf), b, m),
            (a * np.float32(np.nan), b, m),
            (a, b[:, :1], m),
            (a, b.astype(int), m),
            (a, b, m[:, None]),
            (a, b, m.astype(int)),
        ):
            with self.assertRaises(ValueError):
                match(*values)
