"""R7521 non-positional calls and their independently worked answers."""

import ast
import unittest
from importlib import import_module

from rtm_repair_apimemo_data import panel
from rtm_repair_memofrozen_order import entries as order
from rtm_repair_memofrozen_other import entries
from rtm_repair_memopos_feature import paired

_KEY = (
    (((13, 17), 221, 412), ((18, 14), 252, 472), ((12, 19), 228, 425)),
    (((47, 18, 4), 260, 116), ((31, 12, 6), 258, 114), ((69, 24, 3), 279, 135)),
    (((1, 36, 3, 78), 21, 15), ((3, -22, 7, -58), -9, 5), ((-3, 29, 0, -13), -14, -13)),
    (((12, 60), 10, 72), ((60, 90), 36, 150), ((96, 32), 24, 128)),
    (((27, 4), 357, 108), ((16, 15), 225, 240), ((13, 19), 249, 247)),
    (((87, 20), 80, 90), ((141, 12), 144, 138), ((335, 14), 336, 329)),
    (((399, 16), 25, 1), ((967, 28), 35, 13), ((769, 24), 33, 23)),
    (((18, 6, 2, 3), 48, 29), ((20, 9, 1, 7), 69, 37), ((25, 7, 3, 5), 68, 40)),
    (
        (("0033aa",), (0, 51, 170), (255, 204, 85)),
        (("ff8822",), (255, 136, 34), (0, 119, 221)),
        (("6699cc",), (102, 153, 204), (153, 102, 51)),
    ),
    (
        (("cat",), "228", "-.-. .- -"),
        (("dog",), "364", "-.. --- --."),
        (("sun",), "786", "... ..- -."),
    ),
    (
        (("NE",), "northeast", "southwest"),
        (("W",), "west", "east"),
        (("SE",), "southeast", "northwest"),
    ),
    (
        (("box", "07"), {"box": "07"}, {"box": 7}),
        (("age", "24"), {"age": "24"}, {"age": 24}),
        (("lot", "036"), {"lot": "036"}, {"lot": 36}),
    ),
    (
        (("EWNNN",), (0, 3), (2, 3)),
        (("WSEWWN",), (-2, 0), (4, 2)),
        (("SSEN",), (1, -1), (1, 3)),
    ),
    (
        (("2020-03-01", 3), "2020-03-04", "2020-02-27"),
        (("2021-12-28", 7), "2022-01-04", "2021-12-21"),
        (("2023-05-04", 9), "2023-05-13", "2023-04-25"),
    ),
    (
        (("J", "D"), "jack", "diamonds"),
        (("K", "H"), "king", "hearts"),
        (("A", "S"), "ace", "spades"),
    ),
    (
        (("C",), "C E G", "C Eb G"),
        (("F",), "F A C", "F Ab C"),
        (("G",), "G B D", "G Bb D"),
    ),
)


class MemoFrozenOther(unittest.TestCase):
    def test_hand_answers(self):
        for entry, rows in zip(entries(), _KEY, strict=True):
            with self.subTest(labels=entry[:2]):
                for row, expected in zip(entry[2:], rows, strict=True):
                    self.assertEqual(row, tuple(map(repr, expected)))
                    self.assertIs(type(expected[1]), type(expected[2]))

    def test_width_and_features(self):
        items = entries()
        self.assertIsInstance(items, tuple)
        self.assertEqual(len(items), 16)
        self.assertEqual(items, entries())
        self.assertEqual(panel(order() + items, None)["runs"].shape, (32, 3, 3))
        for item in items:
            self.assertEqual(len(item), 5)
            self.assertEqual(len({v for row in item[2:] for v in row[1:]}), 6)
            for args, a, b in item[2:]:
                self.assertIsInstance(ast.literal_eval(args), tuple)
                self.assertLessEqual(len(args), 28)
                for value in (a, b):
                    self.assertLessEqual(len(value), 18)
                    self.assertEqual(repr(ast.literal_eval(value)), value)
                    for v in paired(args, value):
                        self.assertAlmostEqual(float(v @ v), 1)

    def test_distinct_from_all_prior_calls(self):
        items = entries()
        names = {s for item in items for s in item[:2]}
        inputs = {row[0] for item in items for row in item[2:]}
        self.assertEqual(len(names), 32)
        self.assertEqual(len(inputs), 48)
        self.assertEqual(
            len({v for item in items for row in item[2:] for v in row[1:]}), 96
        )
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
        ):
            with self.subTest(module=prefix):
                other = import_module("rtm_repair_" + prefix).entries()
                self.assertTrue(
                    names.isdisjoint(label for item in other for label in item[:2])
                )
                self.assertTrue(
                    inputs.isdisjoint(row[0] for item in other for row in item[2:])
                )
