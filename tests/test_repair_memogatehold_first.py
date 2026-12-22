"""Check the first 32 discrete gate-transfer examples and their thresholds."""

import unittest
from collections import Counter

from rtm_repair_memogatehold_first import FIELDS, pairs


class GateHoldExamples(unittest.TestCase):
    def test_fixed_outputs(self):
        rows = pairs()
        self.assertEqual(len(rows), 32)
        self.assertEqual(len(set(FIELDS)), 8)
        self.assertEqual(len({r[0] for r in rows}), 32)
        self.assertEqual(len({x for r in rows for x in r[3:6]}), 96)
        for name, purposes, fns, h, p, q, expected in rows:
            with self.subTest(tool=name):
                self.assertEqual(len(set(purposes)), 2)
                self.assertEqual(len(fns), 2)
                self.assertEqual(len(h), len(p))
                self.assertEqual(len(h), len(q))
                self.assertIn(len(h), (3, 4, 5))
                values = tuple(fn(*args) for args in (h, p, q) for fn in fns)
                self.assertEqual(values, expected)
                for x in (*h, *p, *q, *values):
                    self.assertIs(type(x), int)
                    self.assertGreater(x, 0)

    def test_question_and_observation_balance(self):
        signs = [[], [], []]
        relative = [[], []]
        for index, row in enumerate(pairs()):
            a, b, c, d, e, f = row[-1]
            direction = (e > f) - (e < f)
            self.assertNotEqual(direction, 0)
            signs[2].append(direction)
            for pos, (left, right) in enumerate(((a, b), (c, d))):
                self.assertEqual(left == right, index % 4 == pos)
                sign = (left > right) - (left < right)
                signs[pos].append(sign)
                relative[pos].append(sign * direction)
        for observations in [*signs[:2], *relative]:
            self.assertEqual(Counter(observations), {-1: 12, 0: 8, 1: 12})
        self.assertEqual(Counter(signs[2]), {-1: 16, 1: 16})

    def test_piecewise_boundaries(self):
        f = {row[0]: row[2] for row in pairs()}
        express, gate = f["gondola_exit_delay"]
        for passengers in (19, 20, 21):
            self.assertEqual(
                express(passengers, 20, 5, 7, 9), 12 if passengers == 21 else 5
            )
            self.assertEqual(
                gate(passengers, 20, 5, 7, 9), 18 if passengers == 21 else 9
            )
        charge, blocks = f["baggage_overweight_charge"]
        for excess, price in [(5, 25), (6, 50)]:
            self.assertEqual(blocks(30 + excess, 30, 8, 42, 25), price)
            self.assertEqual(
                charge(30 + excess, 30, 8, 42, 25), 40 if excess == 5 else 42
            )
        _, dispatch = f["elevator_dispatch_floor"]
        self.assertEqual(dispatch(9, 6, 22, 10, 30), 8)
        self.assertEqual(dispatch(10, 6, 22, 10, 30), 20)
        belt, _ = f["bag_belt_travel_seconds"]
        self.assertEqual(belt(97, 2, 100, 10, 3), 5)
