"""Hand-computed sequence answers and cross-panel checks for R7488."""

import ast
import unittest
from collections import Counter

from rtm_repair_apimemo_numeric import entries as first_numeric
from rtm_repair_apimemo_text import entries as first_text
from rtm_repair_memobind_numeric import entries as third_numeric
from rtm_repair_memobind_text import entries as third_text
from rtm_repair_memolearn_numeric import entries as second_numeric
from rtm_repair_memolearn_text import entries as second_text
from rtm_repair_memopos_sequence import entries

# Hand-computed past, probe and held-out answers. Indices start at zero.
EXPECTED = (
    ((0, 5), (4, 1), (2, 3)),
    ((1, 4), (5, 0), (3, 2)),
    ((0, 2), (1, 4), (3, 6)),
    ((1, 4), (2, 5), (3, 6)),
    (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((1, 2), (0, 3))),
    (([0, 4], [2, 5]), ([0, 3], [1, 5]), ([0, 6], [4, 8])),
    (("ld", "on"), ("oss", "alk"), ("but", "erf")),
    (((3, 5), (0, 3)), ((2, 4), (0, 2)), ((1, 6), (6, 8))),
    (
        ("owl|red|tea", "red|tea|owl"),
        ("fox|sky|elm", "sky|elm|fox"),
        ("bee|oak|dry", "oak|dry|bee"),
    ),
    (
        ([[3, 1], [4, 2]], [[2, 4], [1, 3]]),
        ([[2, 5], [8, 7]], [[7, 8], [5, 2]]),
        ([[9, 6], [0, 3]], [[3, 0], [6, 9]]),
    ),
    (
        ("bat cup eel", "eel cup bat"),
        ("oak red sun", "red oak sun"),
        ("ram toy wig", "wig ram toy"),
    ),
    (("badcfehg", "acbdegfh"), ("apkraldn", "praklnad"), ("nswoibdr", "sonwbrid")),
    (
        ([-2, 4, 3, -1], [3, 4, -2, -1]),
        ([2, -6, -5, 1], [2, 1, -5, -6]),
        ([-4, 2, 7, -3], [7, 2, -4, -3]),
    ),
    (("vlieot", "voeilt"), ("sruany", "snaury"), ("pnleat", "paelnt")),
    (
        ([1, 3, 4, 8, 7], [3, 1, 8, 4, 7]),
        ([2, 5, 6, 9, 1], [5, 2, 9, 6, 1]),
        ([4, 8, 3, 2, 5], [8, 4, 2, 3, 5]),
    ),
    (("b=8;a=2", "a=2;b=8"), ("u=19;r=4", "r=4;u=19"), ("n=6;m=30", "m=30;n=6")),
)


class MemoPosSequence(unittest.TestCase):
    def test_hand_computed_answers(self):
        for pair, expected in zip(entries(), EXPECTED, strict=True):
            with self.subTest(ops=pair[:2]):
                self.assertEqual(
                    tuple(row[1:] for row in pair[2:]),
                    tuple((repr(a), repr(b)) for a, b in expected),
                )

    def test_no_overlap(self):
        prior = (
            first_numeric()
            + first_text()
            + second_numeric()
            + second_text()
            + third_numeric()
            + third_text()
        )
        names = {name for pair in entries() for name in pair[:2]}
        inputs = {row[0] for pair in entries() for row in pair[2:]}
        self.assertEqual(len(names), 32)
        self.assertEqual(len(inputs), 48)
        self.assertTrue(names.isdisjoint(name for pair in prior for name in pair[:2]))
        self.assertTrue(inputs.isdisjoint(row[0] for pair in prior for row in pair[2:]))

    def test_panel_contract(self):
        panel = entries()
        self.assertEqual(len(panel), 16)
        self.assertEqual(panel, entries())
        for i, pair in enumerate(panel):
            with self.subTest(ops=pair[:2]):
                self.assertEqual(len(pair), 5)
                self.assertEqual(len({v for row in pair[2:] for v in row[1:]}), 6)
                for x, a, b in pair[2:]:
                    self.assertIsInstance(ast.literal_eval(x), tuple)
                    self.assertIs(type(ast.literal_eval(a)), type(ast.literal_eval(b)))
                    for text, width in ((x, 28), (a, 18), (b, 18)):
                        self.assertTrue(text.isascii() and text.isprintable())
                        self.assertLessEqual(len(text), width)
                        self.assertEqual(repr(ast.literal_eval(text)), text)
                    if i >= 8:
                        (original,) = ast.literal_eval(x)
                        self.assertEqual(Counter(a), Counter(b))
                        self.assertEqual(Counter(a), Counter(repr(original)))
