"""Independently worked inputs and results for R7581 non-positional calls."""

import ast
import unittest
from importlib import import_module

from rtm_repair_apimemo_data import panel
from rtm_repair_memopos_feature import paired
from rtm_repair_memosigned_order import entries as order
from rtm_repair_memosigned_other import build, entries

_KEY = (
    (
        (("2025-01-06", "2025-03-03"), 40, 16),
        (("2024-07-01", "2024-09-02"), 45, 18),
        (("2023-01-02", "2023-03-13"), 50, 20),
    ),
    (((31, 35), 543, 542), ((19, 23), 219, 218), ((27, 29), 392, 391)),
    (((39, 31, 42), 17, 25), ((39, 51, 54), 33, 21), ((48, 44, 50), 23, 27)),
    (((120, 80), 240, 360), ((210, 120), 280, 490), ((144, 96), 288, 432)),
    (((9, 15, 11), 234, 146), ((12, 8, 13), 252, 164), ((14, 17, 9), 364, 247)),
    (
        (([63, 29, 48, 41, 75],), 152, 256),
        (([24, 74, 51, 85, 28],), 153, 255),
        (([57, 83, 62, 34, 49],), 168, 279),
    ),
    (
        ((10, 50, 23, 400), 270, 130),
        ((20, 70, 52, 600), 216, 384),
        ((15, 55, 34, 800), 420, 380),
    ),
    (((140, 8), 39, 31), ((196, 12), 55, 43), ((236, 14), 66, 52)),
    (
        (("12:34", 3), "15:34", "09:34"),
        (("21:40", -5), "16:40", "02:40"),
        (("01:18", 8), "09:18", "17:18"),
    ),
    (
        ((42, 53, 12, 27), (54, 80), (30, 26)),
        ((64, 32, 21, 16), (85, 48), (43, 16)),
        ((79, 61, 13, 35), (92, 96), (66, 26)),
    ),
    (
        (("paper",), "p.p..", ".a.er"),
        (("cocoa",), "coco.", "....a"),
        (("sunny",), "..nn.", "su..y"),
    ),
    (
        (("Oak", 128), "Oak-130", "Oak-129"),
        (("Bay", 319), "Bay-320", "Bay-321"),
        (("Elm", 684), "Elm-686", "Elm-685"),
    ),
    (
        ((60, 40, 240), (240, 160), (360, 240)),
        ((45, 75, 300), (180, 300), (300, 500)),
        ((80, 64, 400), (400, 320), (500, 400)),
    ),
    (
        (([24, 48, 63], [7, 5, 4]), [17, 43, 59], [31, 53, 67]),
        (([32, 27, 44], [6, 8, 2]), [26, 19, 42], [38, 35, 46]),
        (([81, 73, 47], [9, 4, 3]), [72, 69, 44], [90, 77, 50]),
    ),
    (
        ((80, 32, 48), "300010", "ffcfdf"),
        ((33, 97, 81), "004030", "bfffef"),
        ((119, 87, 135), "200030", "efcfff"),
    ),
    (
        (("Ar", "Xi", 8, 3, 12, 6), "Ar", "Xi"),
        (("Fa", "Up", 15, 5, 7, 2), "Up", "Fa"),
        (("Lo", "Za", 9, 4, 14, 8), "Lo", "Za"),
    ),
)


def outcomes(item):
    return frozenset(v for row in item[2:] for v in row[1:])


class MemoSignedOther(unittest.TestCase):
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
            "memoselect_other",
            "memosigned_order",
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
