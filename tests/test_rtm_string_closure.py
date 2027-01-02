"""Compare prefix search with independent enumeration of whole expressions."""

import unittest
from itertools import product

from rtm_string_closure import minimum


def expressions(atoms):
    # For two rows of length at most 2, every nonempty token spends at
    # least one of the four available characters.
    tokens = [(x, x, 0) for x in "ab"] + [(a, b, 1) for a, b in atoms]
    optimal = {}
    for size in range(5):
        for expression in product(tokens, repeat=size):
            key = tuple("".join(token[i] for token in expression) for i in (0, 1))
            cost = sum(token[2] for token in expression)
            optimal[key] = min(cost, optimal.get(key, cost))
    return optimal


class TestClosure(unittest.TestCase):
    def test_enumeration(self):
        vocab = [("a", ""), ("", "b"), ("a", "b"), ("b", "a"), ("aa", "b")]
        goals = ["", "a", "b", "aa", "ab", "ba", "bb"]
        for mask in range(1 << len(vocab)):
            atoms = [atom for j, atom in enumerate(vocab) if mask & (1 << j)]
            costs = expressions(atoms)
            for pair in product(goals, repeat=2):
                expected = costs.get(pair)
                self.assertEqual(minimum(atoms, pair), expected)
                for k in (0, 1, 2, 4):
                    limited = (
                        expected if expected is not None and expected <= k else None
                    )
                    self.assertEqual(minimum(atoms, pair, limit=k), limited)

    def test_shared_text_and_reuse(self):
        atoms = [("x", "XX", ""), ("", "", ""), ("x", "XX", "")]
        goals = ("αxβxγ", "αXXβXXγ", "αβγ")
        self.assertEqual(minimum(iter(atoms), iter(goals)), 2)
        self.assertIsNone(minimum(atoms, goals, 1))
        self.assertEqual(minimum([], ["x", "x", "x"], 0), 0)
        self.assertEqual(minimum([], [""]), 0)
        self.assertIsNone(minimum([("", "")], ["x", "y"]))

    def test_non_greedy_and_order(self):
        self.assertEqual(minimum([("aX", "aY")], ["aX", "aY"]), 1)
        self.assertIsNone(minimum([("a", "1"), ("b", "2")], ("ab", "21")))
        self.assertEqual(minimum([("x", ""), ("", "y")], ["x", "y"]), 2)

    def test_many_rows_and_limit(self):
        atoms = [tuple("a" if q == i else "" for i in range(10)) for q in range(10)]
        self.assertIsNone(minimum(atoms, ("a",) * 9 + ("b",), limit=4))
        self.assertIsNone(minimum([("x", "")], ["xxxxx", ""], limit=4))
        self.assertEqual(minimum([("x", "")], ["xxxxx", ""]), 5)

    def test_validation(self):
        with self.assertRaises(ValueError):
            minimum([], [])
        with self.assertRaises(ValueError):
            minimum([("x",)], ("x", "y"))
        with self.assertRaises(ValueError):
            minimum([], ["a"], -1)
