"""Check arithmetic, observation collisions and directional balance."""

import unittest
from collections import Counter

from rtm_repair_memotransfercheck_first import FIELDS, pairs


class TransferTools(unittest.TestCase):
    def test_examples(self):
        rows = pairs()
        self.assertEqual(len(set(FIELDS)), 8)
        self.assertEqual(len(rows), 4 * len(FIELDS))
        self.assertEqual(len({row[0] for row in rows}), 32)
        inputs = set()
        for name, purposes, functions, *examples, expected in rows:
            with self.subTest(tool=name):
                self.assertEqual(len(set(purposes)), 2)
                self.assertEqual(len(functions), 2)
                self.assertEqual(len(examples), 3)
                for x in examples:
                    self.assertEqual(len(x), len(examples[0]))
                    self.assertIn(len(x), (3, 4, 5))
                    self.assertTrue(all(type(a) is int and a > 0 for a in x))
                    self.assertNotIn(x, inputs)
                    inputs.add(x)
                outputs = tuple(f(*args) for args in examples for f in functions)
                self.assertEqual(outputs, expected)
                self.assertTrue(all(type(y) is int and y > 0 for y in outputs))

    def test_direction(self):
        relative = [Counter(), Counter()]
        queries = Counter()
        for i, row in enumerate(pairs()):
            expected = row[-1]
            old, recent, query = [
                (a > b) - (a < b)
                for a, b in zip(expected[::2], expected[1::2], strict=True)
            ]
            self.assertNotEqual(query, 0)
            queries[query] += 1
            for pos, sign in enumerate((old, recent)):
                self.assertEqual(sign == 0, i % 4 == pos)
                relative[pos][sign * query] += 1
        self.assertEqual(queries, {1: 16, -1: 16})
        for counts in relative:
            self.assertEqual(counts, {-1: 12, 0: 8, 1: 12})
