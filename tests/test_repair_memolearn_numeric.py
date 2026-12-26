import ast
import unittest

from rtm_repair_apimemo_numeric import entries as old_numeric
from rtm_repair_apimemo_text import entries as old_text
from rtm_repair_memolearn_numeric import entries

# Hand-computed repr strings, in past, probe and request order.
EXPECTED = (
    (("15", "30"), ("35", "840"), ("84", "504")),
    (("5", "2"), ("7", "4"), ("9", "1")),
    (("-13", "-12"), ("4", "5"), ("-1", "0")),
    (("2.0", "4.0"), ("0.5", "0.25"), ("5.0", "25.0")),
    (("6", "1"), ("120", "2"), ("362880", "3")),
    (("5.0", "1.0"), ("10.0", "12.0"), ("7.0", "-5.0")),
    (("3.0", "5.0"), ("-8.0", "10.0"), ("12.0", "13.0")),
    (("-1.5", "0.75"), ("2.5", "-10.0"), ("3.25", "6.5")),
    (
        ("[9, 1, 3]", "[1, 3, 9]"),
        ("[1, 8, 4]", "[1, 4, 8]"),
        ("[5, 2, 6]", "[2, 5, 6]"),
    ),
    (
        ("[1, 3, 4]", "[1, 3, 1, 4]"),
        ("[2, 6, 5]", "[2, 6, 5, 2]"),
        ("[8, 4]", "[8, 4, 8, 4]"),
    ),
    (
        ("[1]", "[1, 3, 5]"),
        ("[4, 8]", "[2, 3, 4, 8]"),
        ("[7]", "[6, 7, 9]"),
    ),
    (
        ("[1, 4, 2, 9]", "[1, 2, 4, 9]"),
        ("[8, 7, 6, 3]", "[8, 6, 7, 3]"),
        ("[5, 2, 4, 0]", "[5, 4, 2, 0]"),
    ),
    (
        ("[0, 3, 0, 1]", "[2, 3, 1]"),
        ("[0, 2]", "[5, 1, 2]"),
        ("[0, 7, 6]", "[9, 7, 6]"),
    ),
    (("[3, 1]", "[5, 7]"), ("[8, 9]", "[2, 4]"), ("[6, 0]", "[1, 3]")),
    (("1", "4"), ("2", "5"), ("3", "6")),
    (
        ("{0: 3, 1: 1, 2: 3}", "{3: 2, 1: 1}"),
        ("{0: 5, 1: 8, 2: 8}", "{5: 1, 8: 2}"),
        ("{0: 9, 1: 9, 2: 2}", "{9: 2, 2: 1}"),
    ),
)


class MemoLearnNumeric(unittest.TestCase):
    def test_all_hand_computed_outputs(self):
        for pair, expected in zip(entries(), EXPECTED, strict=True):
            with self.subTest(ops=pair[:2]):
                self.assertEqual(tuple(row[1:] for row in pair[2:]), expected)

    def test_new_operators_and_inputs(self):
        old = old_numeric() + old_text()
        panel = entries()
        names = {name for pair in panel for name in pair[:2]}
        args = {r[0] for pair in panel for r in pair[2:]}
        self.assertEqual(len(names), 32)
        self.assertEqual(len(args), 48)
        self.assertTrue(names.isdisjoint(name for pair in old for name in pair[:2]))
        self.assertTrue(args.isdisjoint(r[0] for pair in old for r in pair[2:]))

    def test_three_executions_per_pair(self):
        panel = entries()
        self.assertIsInstance(panel, tuple)
        self.assertEqual(len(panel), 16)
        self.assertEqual(panel, entries())
        for pair in panel:
            with self.subTest(ops=pair[:2]):
                self.assertIsInstance(pair, tuple)
                self.assertEqual(len(pair), 5)
                self.assertEqual(len({v for row in pair[2:] for v in row[1:]}), 6)
                for x, a, b in pair[2:]:
                    for literal, width in ((x, 28), (a, 18), (b, 18)):
                        self.assertLessEqual(len(literal), width)
                        self.assertTrue(literal.isascii() and literal.isprintable())
                        self.assertEqual(repr(ast.literal_eval(literal)), literal)
                    self.assertIsInstance(ast.literal_eval(x), tuple)
                    left, right = ast.literal_eval(a), ast.literal_eval(b)
                    self.assertIs(type(left), type(right))
                    self.assertNotEqual(left, right)
