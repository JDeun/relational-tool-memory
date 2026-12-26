"""Synthetic parity checks, including exact ties and cancelling changes."""

import json
import unittest
from math import factorial
from sys import float_info

from rtm_repair_memodaydory_paritycheck import audit


class ParityCheck(unittest.TestCase):
    def test_component_order_and_zero_threshold(self):
        zero = (0, 0)
        for j in range(4):
            p = (2, -2) if j % 2 else (2, 2)
            n = tuple(-v for v in p) if j < 2 else p
            result = audit(zero, p, n, zero, (True, False))
            for mask, signs in enumerate(result["masks"]):
                active = bool(mask & (1 << j))
                self.assertEqual(signs, [active, active and j % 2 == 0])
            expected = [[0, 0] for _ in range(4)]
            expected[j] = [24, 0]
            self.assertEqual(result["fixed"], expected)
            expected[j] = [0, 24 if j % 2 == 0 else 0]
            self.assertEqual(result["lost"], expected)

    def test_transient_repair_and_damage(self):
        # Common odd +2 and common even -2 cancel. Only the twelve orders
        # applying the odd component first ever cross the decision boundary.
        zero = (-0.0, 0.0)
        result = audit(zero, zero, (-4, -4), zero, (True, False))
        self.assertEqual(result["fixed"], [[12, 0], [0, 0], [0, 12], [0, 0]])
        self.assertEqual(result["lost"], [[0, 12], [0, 0], [12, 0], [0, 0]])
        self.assertEqual(result["masks"][15], [False, False])

    def test_exact_subset_weights_and_source_exchange(self):
        args = ((2, -1), (1, -5), (-3, -7), (-1, 1), (True, False))
        result = json.loads(json.dumps(audit(*args), allow_nan=False))
        steps = [(2, 2), (3, -3), (-4, -4), (1, -1)]
        decisions = []
        for mask in range(16):
            subset = [z for j, z in enumerate(steps) if mask & (1 << j)]
            decisions.append(
                [args[3][i] + sum(z[i] for z in subset) > 0 for i in (0, 1)]
            )
        self.assertEqual(result["masks"], decisions)
        # Count orders by the set preceding a step, independently of replay.
        for j in range(4):
            bit = 1 << j
            for i in (0, 1):
                repairs = damage = 0
                for mask in range(16):
                    if mask & bit:
                        continue
                    n = mask.bit_count()
                    weight = factorial(n) * factorial(3 - n)
                    before = decisions[mask][i] == args[4][i]
                    after = decisions[mask | bit][i] == args[4][i]
                    repairs += weight * (after and not before)
                    damage += weight * (before and not after)
                self.assertEqual(result["fixed"][j][i], repairs)
                self.assertEqual(result["lost"][j][i], damage)
        flipped = audit(*(pair[::-1] for pair in args))
        for key in ("fixed", "lost", "masks"):
            self.assertEqual(flipped[key], [pair[::-1] for pair in result[key]])

    def test_cancellation_down_to_subnormal(self):
        tiny = float.fromhex("0x1p-1074")
        big = float_info.max
        result = audit((big, -big), (tiny, -tiny), (big, big), (0, 0), (True, False))
        self.assertEqual(result["masks"][0], [False, False])
        self.assertEqual(result["masks"][-1], [True, False])
        for i, total in enumerate((24, 0)):
            self.assertEqual(
                sum(
                    a[i] - b[i]
                    for a, b in zip(result["fixed"], result["lost"], strict=True)
                ),
                total,
            )

    def test_reject_nonfinite_or_malformed_arguments(self):
        for index in range(5):
            for invalid in ((1,), [0, 1], (0, float("inf")), (float("nan"), 0), None):
                args = [(0, 0)] * 4 + [(False, True)]
                args[index] = invalid
                with self.subTest(index=index), self.assertRaises(ValueError):
                    audit(*args)
        for index in range(5):
            args = [(0, 0)] * 4 + [(False, True)]
            args[index] = (True, 0) if index < 4 else (0, 1)
            with self.assertRaises(ValueError):
                audit(*args)
