"""Independently worked inputs and results for R7551 non-positional calls."""

import ast
import unittest
from importlib import import_module

from rtm_repair_apimemo_data import panel
from rtm_repair_memocenter_order import entries as order
from rtm_repair_memocenter_other import build, entries
from rtm_repair_memopos_feature import paired

_KEY = (
    (((14.5,), 15, 14), ((-28.5,), -29, -28), ((38.5,), 39, 38)),
    (((26, 19), 315, 361), ((29, 18), 517, 324), ((31, 21), 520, 441)),
    (((28, 52, 40), 46, 43), ((77, 35, 53), 45, 50), ((57, 83, 61), 75, 71)),
    (((23, 31), 3974, 5313), ((66, 49), 5032, 1734), ((42, 27), 4632, 4234)),
    (((127, 94), 33, 61), ((142, 77), 65, 12), ((166, 92), 74, 18)),
    (((4, 5), 500, 625), ((5, 4), 1280, 1024), ((4, 8), 2048, 4096)),
    (((34, 721), 33279, 34095), ((81, 945), 80055, 81999), ((57, 283), 56717, 58085)),
    (
        ((17, 5, 13, 4), 201, 133),
        ((15, 7, 12, 8), 124, 204),
        ((21, 9, 14, 6), 240, 252),
    ),
    (
        ((1278.25,), "1,278.25", "1.278,25"),
        ((5403.75,), "5,403.75", "5.403,75"),
        ((3781.5,), "3,781.50", "3.781,50"),
    ),
    (
        ((5, 2, 3, 5), "31/10", "19/10"),
        ((7, 3, 1, 4), "31/12", "25/12"),
        ((9, 4, 2, 7), "71/28", "55/28"),
    ),
    (
        ((12, 8), (-12, 8), (12, -8)),
        ((-5, -24), (5, -24), (-5, 24)),
        ((31, 7), (-31, 7), (31, -7)),
    ),
    (
        (("2024-03-02",), "2024-03-01", "2024-03-04"),
        (("2023-12-31",), "2023-12-29", "2024-01-01"),
        (("2025-01-18",), "2025-01-17", "2025-01-20"),
    ),
    (
        (([42, 68, 20],), [71, 84, 60], [21, 34, 10]),
        (([56, 32, 72],), [78, 66, 86], [28, 16, 36]),
        (([94, 84, 26],), [97, 92, 63], [47, 42, 13]),
    ),
    (
        ((2026, 3), "2026Q1", "2026Q3"),
        ((2022, 9), "2022Q3", "2023Q1"),
        ((2018, 11), "2018Q4", "2019Q2"),
    ),
    (
        (("WWDL",), [3, 3, 1, 0], [2, 2, 1, 0]),
        (("LDWL",), [0, 1, 3, 0], [0, 1, 2, 0]),
        (("WDWD",), [3, 1, 3, 1], [2, 1, 2, 1]),
    ),
    (
        ((17, 5, 2), (3, 1), (1, 6)),
        ((19, 5, 2), (3, 2), (1, 7)),
        ((21, 5, 2), (3, 3), (1, 8)),
    ),
)


def outcomes(item):
    return frozenset(v for row in item[2:] for v in row[1:])


class MemoCenterOther(unittest.TestCase):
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
            "memofeedback_other",
            "memocenter_order",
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
