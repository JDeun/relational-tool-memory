"""Independently worked inputs and results for R7536 non-positional calls."""

import ast
import unittest
from importlib import import_module

from rtm_repair_apimemo_data import panel
from rtm_repair_memofeedback_order import entries as order
from rtm_repair_memofeedback_other import build, entries
from rtm_repair_memopos_feature import paired

_KEY = (
    (((45, 35, 5), 875, 700), ((41, 31, 6), 551, 720), ((50, 32, 6), 760, 840)),
    (((144, 693), 327, 510), ((783, 276), 614, 445), ((231, 858), 440, 649)),
    (((9, 16), 650, 681), ((3, 14), 460, 429), ((6, 20), 580, 585)),
    (((62, 13), 5239, 806), ((35, 16), 4480, 560), ((54, 21), 11907, 1134)),
    (((1512,), 488, 536), ((3310,), 1262, 786), ((5472,), 1376, 2720)),
    (((368, 1020), 142, 226), ((495, 1570), 290, 205), ((420, 1350), 255, 165)),
    (((7, 24), 222, 144), ((4, 40), 140, 240), ((6, 46), 203, 276)),
    (((10, 4), 84, 286), ((10, 5), 126, 1001), ((11, 4), 120, 364)),
    (
        ((49,), "XLIX", "XXXXVIIII"),
        ((34,), "XXXIV", "XXXIIII"),
        ((59,), "LIX", "LVIIII"),
    ),
    (
        ((3, 3), "###/###/###", "###/#.#/###"),
        ((3, 4), "###/###/###/###", "###/#.#/#.#/###"),
        ((4, 3), "####/####/####", "####/#..#/####"),
    ),
    (
        (("tall",), "taller", "tallest"),
        (("tidy",), "tidier", "tidiest"),
        (("brave",), "braver", "bravest"),
    ),
    (
        (("35128",), "351**", "***28"),
        (("97406",), "97***", "**406"),
        (("23091",), "*3*91", "2*0**"),
    ),
    (
        (("tan", 23, 16), {"tan": 39}, {"tan": 23}),
        (("oak", 14, 32), {"oak": 46}, {"oak": 32}),
        (("gem", 55, 27), {"gem": 82}, {"gem": 55}),
    ),
    (
        ((5, 13), "XXXXX", "XXXXXXXX"),
        ((11, 13), "XXXXXXXXXXX", "XX"),
        ((6, 15), "XXXXXX", "XXXXXXXXX"),
    ),
    (
        (("OWL",), [79, 87, 76], [15, 23, 12]),
        (("BAY",), [66, 65, 89], [2, 1, 25]),
        (("RIM",), [82, 73, 77], [18, 9, 13]),
    ),
    (
        (([-3, 5, 1], 2), [1, 0, 1], [0, 1, 0]),
        (([6, 2, 7], 8), [1, 1, 1], [0, 0, 0]),
        (([9, 4, 2], 5), [0, 1, 1], [1, 0, 0]),
    ),
)


def outcomes(item):
    return frozenset(v for row in item[2:] for v in row[1:])


class MemoFeedbackOther(unittest.TestCase):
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
                for value in (a, b):
                    self.assertLessEqual(len(value), 18)
                    self.assertEqual(repr(ast.literal_eval(value)), value)
                    for v in paired(args, value):
                        self.assertAlmostEqual(float(v @ v), 1)

    def test_no_reused_operators_calls_or_output_groups(self):
        items = entries()
        names = {s for item in items for s in item[:2]}
        inputs = {row[0] for item in items for row in item[2:]}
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
        ):
            with self.subTest(module=prefix):
                others = import_module("rtm_repair_" + prefix).entries()
                self.assertTrue(
                    names.isdisjoint(label for item in others for label in item[:2])
                )
                self.assertTrue(
                    inputs.isdisjoint(row[0] for item in others for row in item[2:])
                )
                self.assertTrue(outputs.isdisjoint(outcomes(item) for item in others))
