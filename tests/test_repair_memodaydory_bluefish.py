import unittest
from fractions import Fraction as F
from itertools import combinations

import rtm_repair_memodaydory_bluefish as b


class Corrections(unittest.TestCase):
    def test_exact_emission(self):
        for sign in (-1, 1):
            self.assertEqual(b.channel(sign, sign), F(7, 8))
            table = b.emission(sign)
            self.assertEqual(sum(table.values()), 1)
            self.assertEqual(
                sum(i * j * p for (i, j), p in table.items()), sign * F(27, 64)
            )
            self.assertEqual(b.target(sign), F(1, 2) + sign * F(9, 32))

    def test_current_sum_required(self):
        row = (1, -1)
        self.assertEqual(b.signature(row)[1:], b.signature((-1, -1))[1:])
        self.assertNotEqual(b.signature(row)[0], b.signature((-1, -1))[0])

    def test_inverse(self):
        for row in b.histories(2):
            self.assertEqual(b.reconstruct(b.signature(row)), row)
        with self.assertRaises(ValueError):
            b.reconstruct((1, 1, 1))
        with self.assertRaises(ValueError):
            b.replace((1, 1), (2, 1))

    def test_reach_and_stable_merge(self):
        edges = [(0, 1), (2, 1), (2, 1)]
        self.assertEqual(b.reachable(edges), 3)
        self.assertEqual(b.refine([1, -1, 1], edges), ((0, 1, 0), [2]))
        self.assertEqual(b.refine([1, -1, -1], edges), ((0, 1, 1), [2]))
        self.assertEqual(b.refine([1, 1, -1], edges)[1], [2, 3])

    def test_constructive_separator(self):
        for x, y in combinations(b.histories(2), 2):
            for threshold in (1, 2):
                left, right = x, y
                commands = b.distinguish(x, y, threshold)
                self.assertEqual(len(commands), 3)
                for cmd in commands:
                    left, right = b.replace(left, cmd), b.replace(right, cmd)
                self.assertNotEqual(
                    b.products(left).count(1) >= threshold,
                    b.products(right).count(1) >= threshold,
                )

    def test_three_tool_toy(self):
        data = b.analyze(3)
        self.assertEqual(data["reachable"], 64)
        self.assertEqual(data["one_first_sum_bits"], 6)
        self.assertEqual(data["replacement_states"], 64)
        self.assertEqual(data["replacement_depth"][0], 2)
        self.assertLessEqual(
            len(data["replacement_depth"]) - 1, data["separator_bound"]
        )
        self.assertEqual(data["known_flip_depth"][-1], 8)
        self.assertEqual(sum(F(t["mass"]) for t in data["posterior"]), 1)
