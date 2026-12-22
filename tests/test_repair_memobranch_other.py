"""Independent hand calculations for the non-positional R7503 controls."""

import ast
import unittest
from importlib import import_module

from rtm_repair_apimemo_data import panel
from rtm_repair_memobranch_order import entries as order
from rtm_repair_memobranch_other import entries
from rtm_repair_memopos_feature import paired

_KEY = (
    (((8, 15), 60, 17), ((12, 35), 210, 37), ((9, 40), 180, 41)),
    (((45,), 12.5, 162.0), ((81,), 22.5, 291.6), ((135,), 37.5, 486.0)),
    (((19,), 3060, 152), ((14,), 2160, 77), ((17,), 2700, 119)),
    (
        ((1000, 10, 3), 1331, 1300),
        ((400, 25, 2), 625, 600),
        ((900, 20, 2), 1296, 1260),
    ),
    (
        (([-3, 2, -5],), [3, 2, 5], [9, 4, 25]),
        (([1, -4, -6],), [1, 4, 6], [1, 16, 36]),
        (([-8, 2, 3],), [8, 2, 3], [64, 4, 9]),
    ),
    (((28,), 56, 6), ((36,), 91, 9), ((64,), 127, 7)),
    (
        (([3, 2, 3, 1, 2],), [1], [2, 3]),
        (([4, 7, 5, 7],), [4, 5], [7]),
        (([8, 8, 9, 6, 6, 9, 0],), [0], [6, 8, 9]),
    ),
    (
        ((3672,), (1, 1, 12), (2, 13, 12)),
        ((7505,), (2, 5, 5), (5, 5, 5)),
        ((90061,), (25, 1, 1), (62, 13, 1)),
    ),
    (
        (("fox",), "foxes", "fox's"),
        (("berry",), "berries", "berry's"),
        (("cup",), "cups", "cup's"),
    ),
    (
        (("B4-p9",), "B8-p18", "BB4-p9"),
        (("V2Xq",), "V4Xq", "VV2XXq"),
        (("6aR3",), "12aR6", "6aRR3"),
    ),
    (
        (("map\t  pin",), "map   pin", "map pin"),
        (("ice\t boat",), "ice  boat", "ice boat"),
        (("ox\tdew",), "ox  dew", "ox dew"),
    ),
    (
        (("2024-01-01",), "Monday", "January"),
        (("2024-02-29",), "Thursday", "February"),
        (("2000-04-01",), "Saturday", "April"),
    ),
    (
        (("fig", 3), "3 x fig", "fig,fig,fig"),
        (("yam", 2), "2 x yam", "yam,yam"),
        (("nut", 4), "4 x nut", "nut,nut,nut,nut"),
    ),
    (
        (("14:35",), "1435", "2:35 PM"),
        (("00:40",), "0040", "12:40 AM"),
        (("09:08",), "0908", "9:08 AM"),
    ),
    (
        (([1, "d", 9],), ["d"], [1, 9]),
        ((["b", 5, "u"],), ["b", "u"], [5]),
        (([8, "w", "p", 4],), ["w", "p"], [8, 4]),
    ),
    (
        ((341,), "341 cents", "$3.41"),
        ((2050,), "2050 cents", "$20.50"),
        ((908,), "908 cents", "$9.08"),
    ),
)


class MemoBranchOther(unittest.TestCase):
    def test_hand_calculations(self):
        for item, expected in zip(entries(), _KEY, strict=True):
            with self.subTest(names=item[:2]):
                for row, values in zip(item[2:], expected, strict=True):
                    self.assertEqual(row, tuple(map(repr, values)))
                    self.assertIs(type(values[1]), type(values[2]))
                    self.assertNotEqual(values[1], values[2])

    def test_printable_calls_and_symbolic_encodings(self):
        items = entries()
        self.assertIsInstance(items, tuple)
        self.assertEqual(items, entries())
        self.assertEqual(len(items), 16)
        self.assertEqual(panel(order() + items, None)["runs"].shape, (32, 3, 3))
        for item in items:
            self.assertEqual(len(item), 5)
            for name in item[:2]:
                self.assertTrue(name and name.isascii() and name.isprintable())
            self.assertEqual(
                len({type(ast.literal_eval(s)) for r in item[2:] for s in r[1:]}), 1
            )
            for x, a, b in item[2:]:
                self.assertIsInstance(ast.literal_eval(x), tuple)
                self.assertTrue(all(s.isascii() and s.isprintable() for s in (x, a, b)))
                self.assertTrue(len(x) <= 28 and max(len(a), len(b)) <= 18)
                for result in (a, b):
                    for vector in paired(x, result):
                        self.assertAlmostEqual(float(vector @ vector), 1.0)

    def test_no_reused_names_inputs_or_return_literals(self):
        items = entries()
        names = {s for item in items for s in item[:2]}
        args = {r[0] for item in items for r in item[2:]}
        self.assertEqual(len(names), 32)
        self.assertEqual(len(args), 48)
        self.assertEqual(
            len({v for item in items for r in item[2:] for v in r[1:]}), 96
        )
        for module in (
            "apimemo_numeric",
            "apimemo_text",
            "memolearn_numeric",
            "memolearn_text",
            "memobind_numeric",
            "memobind_text",
            "memopos_sequence",
            "memopos_control",
            "memobranch_order",
        ):
            with self.subTest(module=module):
                others = import_module("rtm_repair_" + module).entries()
                self.assertTrue(
                    names.isdisjoint(s for item in others for s in item[:2])
                )
                self.assertTrue(
                    args.isdisjoint(r[0] for item in others for r in item[2:])
                )
