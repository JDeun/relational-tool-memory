"""Synthetic enumeration of feasible corrections and evidence-only row masks."""

import itertools
import unittest

import numpy as np
from rtm_repair_memodaydory_bridge_bound import bounds, masks, minimum


def brute(capacity, diff, need):
    """Try every assignment, directly scoring each leave-one-out comparison."""
    best = None
    for fixes in itertools.product(*(range(m + 1) for m in capacity)):
        count = sum(fixes)
        if count < need:
            continue
        for i, gap in enumerate(diff):
            retained = sum(fixes[:i] + fixes[i + 1 :])
            if gap + retained <= 0:
                break
        else:
            best = count if best is None else min(best, count)
    return best


class BridgeBound(unittest.TestCase):
    def compare(self, capacity, diff, need, expected):
        m = np.array(capacity, dtype=np.int64)
        d = np.array(diff, dtype=np.int64)
        result = minimum(m, d, need)
        if expected is None:
            self.assertIsNone(result, (capacity, diff, need))
        else:
            self.assertIs(type(result), int)
            self.assertEqual(result, expected, (capacity, diff, need))
        np.testing.assert_array_equal(m, capacity)
        np.testing.assert_array_equal(d, diff)

    def test_strict_ties_and_negative_margins(self):
        # A total win is insufficient if every gain vanishes in one exclusion.
        self.compare([4, 0, 0], [0, 5, 5], 1, None)
        self.compare([2, 1, 1], [0, 0, 0], -2, 2)
        self.compare([1, 2, 1], [-2, 0, 1], 0, 3)
        self.compare([1, 2, 1], [-3, 0, 1], 0, None)
        self.compare([0, 0], [1, 2], -5, 0)
        self.compare([0, 0], [1, 2], 1, None)
        self.compare([2, 1], [1, 1], 3, 3)
        self.compare([2, 1], [1, 1], 4, None)
        self.compare([0, 0, 0, 1, 0, 0, 0, 1], [0] * 8, 1, 2)

    def test_brute_allocations(self):
        for n in (2, 3):
            for capacity in itertools.product(range(3), repeat=n):
                for diff in itertools.product((-2, 0, 1), repeat=n):
                    for need in (-1, 0, 1, 3, 5):
                        self.compare(capacity, diff, need, brute(capacity, diff, need))
        rng = np.random.default_rng(8503)
        for _ in range(80):
            capacity = rng.integers(0, 3, size=5).tolist()
            diff = rng.integers(-4, 4, size=5).tolist()
            need = int(rng.integers(-4, 13))
            self.compare(capacity, diff, need, brute(capacity, diff, need))

    def test_explicit_cascading_masks(self):
        strong = np.array(
            [[0, 0], [0, 0], [1, 0], [0, 1], [1, 0], [1, 1], [1, 1], [1, 1], [1, 1]],
            dtype=bool,
        )
        sign = np.array(
            [[0, 1], [0, 1], [0, 1], [1, 0], [1, 0], [1, 1], [0, 1], [1, 0], [1, 0]],
            dtype=bool,
        )
        gate = np.array([0.25, 0, 1, -1, 0, 0.25, -0.25, 0.25, 0], dtype=np.float32)
        sent = np.zeros_like(strong)
        sent[2, 1] = sent[3, 0] = True
        # Each string specifies selected endpoints in their original order.
        expected = {
            "A": "11 00 00 00 00 00 00 00 00",
            "B": "11 11 00 00 01 00 00 00 00",
            "C": "11 11 00 00 01 11 11 00 00",
            "D": "11 11 11 11 01 11 11 00 00",
            "E": "11 11 11 11 11 11 11 11 11",
        }
        result = masks(strong, sent, sign, gate)
        self.assertEqual(set(result), set(expected))
        for key, codes in expected.items():
            target = [[bit == "1" for bit in code] for code in codes.split()]
            np.testing.assert_array_equal(result[key], target, err_msg=key)

    def test_all_confidence_sign_and_gate_combinations(self):
        pairs = list(itertools.product((False, True), repeat=2))
        cases = list(itertools.product(pairs, pairs, (-1, -0.25, 0, 0.25, 1)))
        confidence, signs, strengths = zip(*cases, strict=True)
        strong = np.array(confidence)
        sign = np.array(signs)
        gate = np.array(strengths, dtype=np.float32)
        sent = ~strong & strong[:, ::-1] & (gate[:, None] != 0)
        before = tuple(a.copy() for a in (strong, sent, sign, gate))
        result = masks(strong, sent, sign, gate)
        swapped = masks(strong[:, ::-1], sent[:, ::-1], sign[:, ::-1], gate)
        for key in "ABCDE":
            self.assertEqual(result[key].dtype, np.bool_)
            self.assertEqual(result[key].shape, strong.shape)
            np.testing.assert_array_equal(result[key][:, ::-1], swapped[key])
        for i, (confident, bits, g) in enumerate(cases):
            both_weak = not any(confident)
            transfer = sum(confident) == 1 and g != 0
            conflict = all(confident) and (
                (g > 0 and bits[0] == bits[1]) or (g < 0 and bits[0] != bits[1])
            )
            for side in (0, 1):
                resume = not confident[side] and not transfer
                wanted = (
                    both_weak and g != 0,
                    resume,
                    resume or conflict,
                    resume or conflict or transfer,
                    True,
                )
                self.assertEqual(tuple(result[k][i, side] for k in "ABCDE"), wanted)
        for actual, original in zip((strong, sent, sign, gate), before, strict=True):
            np.testing.assert_array_equal(actual, original)

    def test_ceiling_requires_distributed_errors(self):
        yes = np.ones((4, 2), bool)
        good = yes.copy()
        good[0] = False
        groups = np.array([4, 3, 5, 6])
        full = np.ones_like(yes)
        a = bounds({"E": full}, groups, good, good, 6, yes)["scopes"]["E"]
        self.assertEqual(a["ceiling"], 8)
        self.assertIsNone(a["minimumCorrections"])
        self.assertEqual(a["worstLeaveOneOut"], 0)
        good[0, 1] = True
        good[2, 1] = False
        b = bounds({"E": full}, groups, good, good, 6, yes)["scopes"]["E"]
        self.assertEqual(b["minimumCorrections"], 2)
        self.assertEqual(b["worstLeaveOneOut"], 1)
        c = bounds({"E": full}, groups, good, good, 8, yes)["scopes"]["E"]
        self.assertIsNone(c["minimumCorrections"])
