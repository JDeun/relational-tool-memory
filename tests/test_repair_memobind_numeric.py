"""Manual answers and disjointness checks for the R7475 numeric panel."""

import ast
import unittest

from rtm_repair_apimemo_numeric import entries as first_numeric
from rtm_repair_apimemo_text import entries as first_text
from rtm_repair_memobind_numeric import entries
from rtm_repair_memolearn_numeric import entries as second_numeric
from rtm_repair_memolearn_text import entries as second_text

# Hand-computed outputs for past, probe and query. Preserve dictionary order.
EXPECTED = (
    ((18, 22), (16, 24), (15, 20)),
    ((5, 6), (-5, 4), (24, 11)),
    ((6, 14), (8, 32), (5, 9)),
    ((14, 6), (5, 3), (16, 7)),
    ((17, 5), (12, 13), (7, 25)),
    ((13, 9), (8, 4), (6, -10)),
    ((11, 48), (13, 108), (12, 50)),
    ((8, 21), (13, 28), (89, 66)),
    (([3, 8, 10], [3, 2, -3]), ([6, 8, 17], [6, -4, 7]), ([1, -2, 2], [1, -4, 7])),
    (([2, 8, 3, 5], [2, 8, 5]), ([4, 7, 9, 1], [4, 7, 9]), ([7, 8, 0, 6], [7, 0, 6])),
    (
        ([2, 0, 3, 1], [3, 2, 1, 0]),
        ([3, 0, 1, 2], [2, 3, 0, 1]),
        ([3, 2, 0, 1], [1, 0, 3, 2]),
    ),
    (([9, 8], [5, 12]), ([4, 9], [12, 1]), ([9, 3], [7, 5])),
    (([2, 11, 12], [3, 14, 8]), ([6, 17, 5], [2, 11, 15]), ([15, 22, 8], [12, 23, 10])),
    (([-3, 1, 3], [-2, 0, 4]), ([2, 0, -2], [4, 0, -1]), ([1, -4, 4], [0, -3, 0])),
    (([2], [1]), ([1, 4], [3]), ([2, 4], [1, 3])),
    (
        ({1: 7, 3: 6}, {7: 1, 6: 3}),
        ({2: 0, 8: 5}, {0: 2, 5: 8}),
        ({9: 3, 6: 4}, {3: 9, 4: 6}),
    ),
)


class MemoBindNumeric(unittest.TestCase):
    def test_hand_computed_values(self):
        for pair, expected in zip(entries(), EXPECTED, strict=True):
            with self.subTest(ops=pair[:2]):
                self.assertEqual(
                    tuple(row[1:] for row in pair[2:]),
                    tuple((repr(a), repr(b)) for a, b in expected),
                )

    def test_disjoint_panels(self):
        prior = first_numeric() + first_text() + second_numeric() + second_text()
        panel = entries()
        names = {name for pair in panel for name in pair[:2]}
        args = {row[0] for pair in panel for row in pair[2:]}
        self.assertEqual(len(names), 32)
        self.assertEqual(len(args), 48)
        self.assertTrue(names.isdisjoint(name for pair in prior for name in pair[:2]))
        self.assertTrue(args.isdisjoint(row[0] for pair in prior for row in pair[2:]))

    def test_panel_contract(self):
        panel = entries()
        self.assertEqual(len(panel), 16)
        self.assertEqual(panel, entries())
        for pair in panel:
            with self.subTest(ops=pair[:2]):
                self.assertEqual(len(pair), 5)
                self.assertEqual(
                    len({value for row in pair[2:] for value in row[1:]}), 6
                )
                for x, a, b in pair[2:]:
                    self.assertIsInstance(ast.literal_eval(x), tuple)
                    self.assertIs(type(ast.literal_eval(a)), type(ast.literal_eval(b)))
                    for text, width in ((x, 28), (a, 18), (b, 18)):
                        self.assertTrue(text.isascii() and text.isprintable())
                        self.assertLessEqual(len(text), width)
                        self.assertEqual(repr(ast.literal_eval(text)), text)
