"""Independently worked inputs and results for R7596 non-positional calls."""

import ast
import unittest
from importlib import import_module

from rtm_repair_apimemo_data import panel
from rtm_repair_memofit_order import entries as order
from rtm_repair_memofit_other import build, entries
from rtm_repair_memopos_feature import paired

_KEY = (
    (((36, 4, 42, 18), 78, 80), ((10, 10, 72, 8), 82, 70), ((48, 12, 20, 20), 68, 65)),
    (((37, 22), 110, 176), ((54, 18), 126, 144), ((81, 47), 517, 564)),
    (((5, 5), 1280, 1020), ((6, 6), 18750, 15630), ((5, 8), 19208, 16800)),
    (((960, 20, 5), 48, 64), ((936, 18, 5), 52, 72), ((1176, 21, 7), 56, 84)),
    (
        ((210, 17, 52, 11), 130, 186),
        ((67, 14, 354, 23), 250, 324),
        ((595, 24, 741, 15), 107, 185),
    ),
    (((14, 12, 9), 548, 116), ((12, 12, 12), 600, 120), ((15, 11, 6), 410, 104)),
    (((152, 25), 38, 76), ((200, 81), 162, 180), ((325, 64), 208, 260)),
    (((93, 4, 6), 31, 62), ((91, 4, 7), 32, 59), ((99, 3, 8), 41, 58)),
    (
        (("red", "dog", "d"), "dog", "red"),
        (("arc", "tea", "a"), "arc", "tea"),
        (("bud", "rib", "b"), "bud", "rib"),
    ),
    (
        ((360, 2, 3), (180, 180), (144, 216)),
        ((700, 4, 3), (350, 350), (400, 300)),
        ((540, 5, 4), (270, 270), (300, 240)),
    ),
    (
        ((60, 48, 9, 7), "6x6", "8x5"),
        ((74, 64, 8, 11), "9x5", "6x8"),
        ((65, 53, 10, 14), "6x3", "4x5"),
    ),
    (
        (([(0, 0), (1, 1), (3, 3)],), [3, 8, 8], [2, 4, 8]),
        (([(0, 3), (3, 0), (1, 2)],), [5, 5, 8], [4, 4, 6]),
        (([(2, 5), (0, 1), (1, 7)],), [8, 5, 5], [8, 3, 3]),
    ),
    (
        (([82, 71, 45], [77, 65, 51]), [77, 65, 45], [82, 71, 51]),
        (([28, 34, 56], [42, 37, 48]), [28, 34, 48], [42, 37, 56]),
        (([36, 18, 99], [31, 64, 57]), [31, 18, 57], [36, 64, 99]),
    ),
    (
        ((26, 39, 28, 12), (40, 45), (54, 51)),
        ((11, 64, 40, 22), (31, 75), (51, 86)),
        ((37, 21, 14, 18), (44, 30), (51, 39)),
    ),
    (
        ((483, 2, 20), "22 pcs", "23 pcs"),
        ((757, 3, 21), "31 pcs", "32 pcs"),
        ((885, 1, 24), "35 pcs", "36 pcs"),
    ),
    (
        ((17100,), "19 yd", "56 ft"),
        ((24500,), "27 yd", "80 ft"),
        ((28300,), "31 yd", "93 ft"),
    ),
)


def outcomes(item):
    return frozenset(v for row in item[2:] for v in row[1:])


class MemoFitOther(unittest.TestCase):
    def test_hand_answers(self):
        for entry, rows in zip(entries(), _KEY, strict=True):
            with self.subTest(names=entry[:2]):
                for row, expected in zip(entry[2:], rows, strict=True):
                    self.assertEqual(row, tuple(map(repr, expected)))
                    self.assertIs(type(expected[1]), type(expected[2]))

    def test_historical_calls_only(self):
        def replay(left, right, past, check, query):
            return tuple(
                (repr(args), repr(left[1](*args)), repr(right[1](*args)))
                for args in (past, check)
            )

        self.assertEqual(build(replay), tuple(item[2:4] for item in entries()))

    def test_fixed_width_and_unit_vectors(self):
        items = entries()
        self.assertIsInstance(items, tuple)
        self.assertEqual(len(items), 16)
        self.assertEqual(items, entries())
        self.assertEqual(panel(order() + items, None)["runs"].shape, (32, 3, 3))
        for item in items:
            self.assertEqual(len(item), 5)
            self.assertEqual(len(outcomes(item)), 6)
            self.assertTrue(
                all(s and s.isascii() and s.isprintable() for s in item[:2])
            )
            for args, a, b in item[2:]:
                self.assertTrue(
                    all(s.isascii() and s.isprintable() for s in (args, a, b))
                )
                self.assertIsInstance(ast.literal_eval(args), tuple)
                self.assertLessEqual(len(args), 28)
                self.assertEqual(len(a), len(b))
                for value in (a, b):
                    self.assertLessEqual(len(value), 18)
                    self.assertEqual(repr(ast.literal_eval(value)), value)
                    for v in paired(args, value):
                        self.assertAlmostEqual(float(v @ v), 1)

    def test_distinct_candidate_encodings(self):
        for item in entries():
            for x, a, b in item[2:]:
                with self.subTest(args=x):
                    for left, right in zip(paired(x, a), paired(x, b), strict=True):
                        self.assertTrue((left != right).any())

    def test_no_reused_operators_calls_or_output_groups(self):
        items = entries()
        names = {s for item in items for s in item[:2]}

        def canonical(x):
            return tuple(sorted(map(repr, ast.literal_eval(x))))

        inputs = {canonical(row[0]) for item in items for row in item[2:]}
        outputs = {outcomes(item) for item in items}
        self.assertEqual(len(names), 32)
        self.assertEqual(len(inputs), 48)
        self.assertEqual(len(set().union(*outputs)), 96)
        for prefix in (
            "apimemo_numeric",
            "apimemo_text",
            "memolearn_numeric",
            "memolearn_text",
            "memobind_numeric",
            "memobind_text",
            "memopos_sequence",
            "memopos_control",
            "memobranch_order",
            "memobranch_other",
            "memofrozen_order",
            "memofrozen_other",
            "memofeedback_order",
            "memofeedback_other",
            "memocenter_order",
            "memocenter_other",
            "memoselect_order",
            "memoselect_other",
            "memosigned_order",
            "memosigned_other",
            "memofit_order",
        ):
            with self.subTest(module=prefix):
                others = import_module("rtm_repair_" + prefix).entries()
                self.assertTrue(
                    names.isdisjoint(label for item in others for label in item[:2])
                )
                self.assertTrue(
                    inputs.isdisjoint(
                        canonical(row[0]) for item in others for row in item[2:]
                    )
                )
                self.assertTrue(outputs.isdisjoint(outcomes(item) for item in others))
