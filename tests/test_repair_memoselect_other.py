"""Independently worked inputs and results for R7566 non-positional calls."""

import ast
import unittest
from importlib import import_module

from rtm_repair_apimemo_data import panel
from rtm_repair_memopos_feature import paired
from rtm_repair_memoselect_order import entries as order
from rtm_repair_memoselect_other import build, entries

_KEY = (
    (((13,), 455, 819), ((22,), 2024, 3795), ((25,), 2925, 5525)),
    (((7, 7), 21, 34), ((8, 8), 28, 43), ((9, 11), 53, 36)),
    (((175, 23, 4), 92, 83), ((188, 15, 6), 90, 98), ((147, 22, 3), 66, 81)),
    (
        (([66, 28, 70, 11, 43],), 38, 23),
        (([8, 37, 19, 41, 73],), 22, 18),
        (([58, 76, 1, 90, 26],), 50, 32),
    ),
    (
        ((110, 172, 204), 157, 162),
        ((205, 148, 121), 163, 158),
        ((99, 231, 222), 165, 184),
    ),
    (((600, 25, 20), 750, 480), ((420, 14, 21), 280, 630), ((324, 24, 18), 432, 243)),
    (
        ((125, 80, 6, 4), 660, 500),
        ((160, 42, 3, 5), 716, 800),
        ((142, 90, 4, 6), 672, 852),
    ),
    (((2, 9), 512, 511), ((3, 7), 2187, 1093), ((3, 6), 729, 364)),
    (
        (("2020-12-31",), "2020-W53", "2020-366"),
        (("2024-01-04",), "2024-W01", "2024-004"),
        (("2022-01-02",), "2021-W52", "2022-002"),
    ),
    (
        ((11, 14, 2), (39, 14), (11, 36)),
        ((16, 20, 3), (76, 20), (16, 68)),
        ((15, 18, 4), (87, 18), (15, 78)),
    ),
    (
        (("trade",), "trader", "traded"),
        (("print",), "printer", "printed"),
        (("dance",), "dancer", "danced"),
    ),
    (
        (("AAbbbB",), {"a": 2, "b": 1}, {"a": 0, "b": 3}),
        (("AAAbbbBb",), {"a": 3, "b": 1}, {"a": 0, "b": 4}),
        (("aaaaABBBB",), {"a": 1, "b": 4}, {"a": 4, "b": 0}),
    ),
    (
        (("cab?baa",), "cababaa", "cabcbaa"),
        (("ill?kli",), "illlkli", "illkkli"),
        (("m?syssm",), "mssyssm", "mysyssm"),
    ),
    (
        ((16, 12, 20, 14), (36, 14), (20, 26)),
        ((18, 28, 32, 10), (50, 28), (32, 38)),
        ((23, 17, 15, 26), (38, 26), (23, 43)),
    ),
    (
        (([-1, 4, -8, 2],), [0, 4, 0, 2], [1, 0, 8, 0]),
        (([3, -6, -5, 7],), [3, 0, 0, 7], [0, 6, 5, 0]),
        (([5, 2, -7, -3],), [5, 2, 0, 0], [0, 0, 7, 3]),
    ),
    (
        ((875, 126, 34), "715 g", "749 g"),
        ((562, 83, 19), "460 g", "479 g"),
        ((947, 155, 53), "739 g", "792 g"),
    ),
)


def outcomes(item):
    return frozenset(v for row in item[2:] for v in row[1:])


class MemoSelectOther(unittest.TestCase):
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
                    self.assertTrue((paired(x, a)[1] != paired(x, b)[1]).any())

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
