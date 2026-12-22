"""Independent literal answers for the boundary and ordering panel."""

import ast
import unittest
from collections import Counter

from rtm_repair_apimemo_numeric import entries as first_numeric
from rtm_repair_apimemo_text import entries as first_text
from rtm_repair_memobind_numeric import entries as third_numeric
from rtm_repair_memobind_text import entries as third_text
from rtm_repair_memobranch_order import entries
from rtm_repair_memolearn_numeric import entries as second_numeric
from rtm_repair_memolearn_text import entries as second_text
from rtm_repair_memopos_control import entries as fourth_control
from rtm_repair_memopos_sequence import entries as fourth_sequence

# Hand-computed outputs in the order of the two prior calls and the new query.
EXPECTED = (
    ((1, 5), (0, 3), (4, 2)),
    ((1, 6), (5, 2), (3, 4)),
    ((5, 0), (1, 4), (2, 3)),
    (((3, 5), (1, 4)), ((2, 5), (4, 6)), ((2, 6), (1, 3))),
    (("arb", "mle"), ("rne", "gat"), ("inti", "pang")),
    ((1, 4), (2, 5), (3, 7)),
    (((5, 8), (2, 10)), ((4, 7), (1, 12)), ((6, 8), (3, 9))),
    (((0, 2), (5, 7)), ((4, 6), (0, 3)), ((4, 7), (2, 3))),
    (("cobtla", "calobt"), ("braydn", "bndray"), ("meawod", "mdoeaw")),
    (
        ([7, 2, 5, 9], [2, 5, 7, 9]),
        ([1, 6, 3, 4], [1, 3, 4, 6]),
        ([2, 8, 4, 5], [8, 5, 4, 2]),
    ),
    (("namgo", "maogn"), ("llohow", "howoll"), ("orcket", "rockte")),
    (
        ("go sun opal", "opal sun go"),
        ("an dot rain", "rain dot an"),
        ("a mid clover", "clover mid a"),
    ),
    (("8:12:31", "12:31:8"), ("7:29:50", "29:50:7"), ("3:15:104", "104:15:3")),
    (("ancony", "ncanyo"), ("alfonc", "lfanco"), ("unjleg", "njuegl")),
    (
        ("blurtniep", "beintrulp"),
        ("scacworre", "srrowcace"),
        ("watfllaer", "weallftar"),
    ),
    (("fed rin", "ren fid"), ("cig bat", "bit cag"), ("ptone sath", "stonh pate")),
)


class MemoBranchOrder(unittest.TestCase):
    def test_manual_outputs(self):
        for pair, answers in zip(entries(), EXPECTED, strict=True):
            with self.subTest(operators=pair[:2]):
                self.assertEqual(
                    tuple(row[1:] for row in pair[2:]),
                    tuple((repr(a), repr(b)) for a, b in answers),
                )

    def test_panel_disjointness(self):
        old = (
            first_numeric()
            + first_text()
            + second_numeric()
            + second_text()
            + third_numeric()
            + third_text()
            + fourth_control()
            + fourth_sequence()
        )
        names = {name for pair in entries() for name in pair[:2]}
        calls = {row[0] for pair in entries() for row in pair[2:]}
        self.assertEqual(len(names), 32)
        self.assertEqual(len(calls), 48)
        self.assertTrue(names.isdisjoint(name for pair in old for name in pair[:2]))
        self.assertTrue(calls.isdisjoint(row[0] for pair in old for row in pair[2:]))
        prior_outputs = {tuple(row[1:] for row in pair[2:]) for pair in old}
        for pair in entries():
            self.assertNotIn(tuple(row[1:] for row in pair[2:]), prior_outputs)

    def test_contract_and_reorderings(self):
        panel = entries()
        self.assertEqual(panel, entries())
        self.assertEqual(len(panel), 16)
        for i, pair in enumerate(panel):
            with self.subTest(operators=pair[:2]):
                self.assertEqual(len(pair), 5)
                self.assertEqual(len({v for row in pair[2:] for v in row[1:]}), 6)
                for x, a, b in pair[2:]:
                    args = ast.literal_eval(x)
                    self.assertIsInstance(args, tuple)
                    self.assertIs(type(ast.literal_eval(a)), type(ast.literal_eval(b)))
                    for text, width in ((x, 28), (a, 18), (b, 18)):
                        self.assertTrue(text.isascii() and text.isprintable())
                        self.assertLessEqual(len(text), width)
                        self.assertEqual(repr(ast.literal_eval(text)), text)
                    if i >= 8:
                        self.assertEqual(Counter(a), Counter(b))
                        self.assertEqual(Counter(a), Counter(repr(args[0])))
