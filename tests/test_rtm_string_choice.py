"""Check the direct policy against exhaustive contingent decision rules."""

import unittest
from itertools import product

from rtm_string_choice import choose, predict, values


class TestStringChoice(unittest.TestCase):
    def test_expand_or_compress(self):
        a = ("x", "m", "AA", "a")
        b = ("x", "n", "AA", "a")
        c = ("y", "m", "BB", "b")
        expanded = ([a, c, a, b], [1, 4, 2, 2])
        compressed = ([a, c, b], [3, 4, 2])
        self.assertEqual(values(*expanded), values(*compressed))
        self.assertEqual(values(*expanded), (5 / 9, [1, 6 / 9]))
        self.assertEqual(predict(*expanded), ("AA", "a"))
        self.assertEqual(predict(*expanded, 1, "m"), ("BB", "b"))
        self.assertEqual(choose(*expanded), 0)

    def test_query_adapts_to_weights(self):
        rows = [("x", "p", "A", "x"), ("y", "p", "B", "x"), ("x", "q", "C", "x")]
        self.assertEqual(choose(rows, [5, 4, 1]), 0)
        self.assertEqual(choose(rows, [5, 1, 4]), 1)
        self.assertEqual(choose(rows, [5, 1, 1 + 1e-13]), 0)

    def test_tie_order_and_zero_mass(self):
        rows = [("x", "A", "a"), ("y", "B", "b"), ("y", "A", "a")]
        self.assertEqual(predict(rows, [1, 2, 1]), ("A", "a"))
        self.assertEqual(predict(rows, [1, 1, 1], 0, "y"), ("B", "b"))
        self.assertEqual(predict(rows, [0, 1, 1]), ("B", "b"))
        self.assertIsNone(predict(rows, [0, 1, 1], 0, "x"))
        self.assertIsNone(predict(rows, [1, 1, 1], 0, "missing"))

    def test_decision_rules(self):
        # Three available target pairs. For every world set, enumerate all
        # maps from the possible binary reply to a predicted target pair.
        pairs = [("u", "v"), ("u", "z"), ("w", "v")]
        choices = list(product(pairs, repeat=2))
        weights = [1, 2, 3, 4]
        for replies in product("01", repeat=4):
            for targets in product(pairs, repeat=4):
                rows = [(r, *t) for r, t in zip(replies, targets, strict=True)]
                before, after = values(rows, weights)
                best = max(
                    sum(
                        weight
                        for weight, t in zip(weights, targets, strict=True)
                        if t == pred
                    )
                    for pred in pairs
                )
                exact = max(
                    sum(
                        weight
                        for weight, t, r in zip(weights, targets, replies, strict=True)
                        if t == rule[int(r)]
                    )
                    for rule in choices
                )
                self.assertEqual(before, best / 10)
                self.assertEqual(after, [exact / 10])
                self.assertGreaterEqual(after[0], before)

    def test_no_probes_and_validation(self):
        rows = [("u", "v")]
        self.assertEqual(values(rows, [2]), (1.0, []))
        self.assertEqual(predict(rows, [2]), ("u", "v"))
        with self.assertRaises(ValueError):
            choose(rows, [1])
        with self.assertRaises(ValueError):
            predict(rows, [1], 0, "u")
        for weights in ([0], [-1], [float("nan")], [float("inf")], [], [1, 1]):
            with self.assertRaises(ValueError):
                values(rows, weights)
        with self.assertRaises(ValueError):
            values([("a",), ("b", "c")], [1, 2])
