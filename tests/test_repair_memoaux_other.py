"""R7641 hand computations, display constraints and previous-panel separation."""

import ast
import unittest
from importlib import import_module

from rtm_repair_memoaux_other import factory

_KEY = (
    ((376, 389), (411, 378), (359, 382), (420, 402)),
    ((531, 489), (509, 551), (546, 486), (508, 572)),
    ((676, 724), (732, 618), (610, 685), (650, 635)),
    ((864, 768), (844, 932), (722, 898), (883, 767)),
    ((122, 130), (136, 144), (150, 158), (164, 172)),
    ((236, 268), (264, 296), (292, 324), (320, 352)),
    ((342, 414), (384, 456), (426, 498), (468, 540)),
    ((440, 568), (496, 624), (552, 680), (608, 736)),
    (("06:12", "06:18"), ("09:24", "09:30"), ("16:36", "16:42"), ("22:54", "23:00")),
    (("07:20", "07:30"), ("11:30", "11:40"), ("17:00", "17:10"), ("23:50", "00:00")),
    (("08:00", "08:15"), ("12:15", "12:30"), ("19:30", "19:45"), ("20:45", "21:00")),
    (("05:00", "05:20"), ("13:20", "13:40"), ("18:40", "19:00"), ("21:40", "22:00")),
    (((24, 3), (20, 3)), ((37, 6), (31, 4)), ((49, 7), (41, 5)), ((60, 4), (50, 4))),
    (
        ((24, 14), (20, 14)),
        ((30, 15), (25, 15)),
        ((36, 16), (30, 16)),
        ((42, 17), (35, 17)),
    ),
    (
        ((18, 14), (15, 14)),
        ((24, 15), (20, 15)),
        ((30, 16), (25, 16)),
        ((36, 17), (30, 17)),
    ),
    (
        ((24, 22), (20, 22)),
        ((30, 23), (25, 23)),
        ((36, 24), (30, 24)),
        ((42, 25), (35, 25)),
    ),
    (
        ((2, 2, 6), (5, 1, 3)),
        ((1, 5, 4), (2, 2, 7)),
        ((4, 1, 3), (1, 4, 0)),
        ((7, 0, 3), (4, 3, 6)),
    ),
    (
        ((1, 2, 5), (3, 2, 1)),
        ((3, 6, 1), (7, 2, 5)),
        ((3, 5, 7), (1, 9, 3)),
        ((0, 8, 4), (4, 4, 0)),
    ),
    (
        ((1, 4, 1), (6, 1, 4)),
        ((2, 0, 7), (3, 5, 2)),
        ((5, 3, 3), (0, 8, 2)),
        ((8, 6, 2), (3, 1, 7)),
    ),
    (
        ((0, 1, 3), (6, 5, 3)),
        ((3, 2, 6), (9, 4, 0)),
        ((7, 4, 1), (1, 2, 7)),
        ((5, 8, 2), (1, 2, 8)),
    ),
    ((120, 143), (195, 224), (288, 323), (399, 440)),
    ((143, 168), (224, 255), (323, 360), (440, 483)),
    ((168, 195), (255, 288), (360, 399), (483, 528)),
    ((195, 224), (288, 323), (399, 440), (528, 575)),
    (
        ("10000011", "11000010"),
        ("10000010", "11000011"),
        ("10000100", "11000110"),
        ("10001000", "11001100"),
    ),
    (
        ("100000101", "110000111"),
        ("100000110", "110000101"),
        ("100001001", "110001101"),
        ("100001010", "110001111"),
    ),
    (
        ("1000000011", "1100000010"),
        ("1000000111", "1100000100"),
        ("1000001011", "1100001110"),
        ("1000001111", "1100001000"),
    ),
    (
        ("10000000010", "11000000011"),
        ("10000000110", "11000000101"),
        ("10000001010", "11000001111"),
        ("10000001110", "11000001001"),
    ),
    (("0001", "0010"), ("0011", "0100"), ("0101", "0110"), ("0111", "1000")),
    (("1001", "0010"), ("0011", "0110"), ("1101", "0100"), ("0111", "1000")),
    (("0011", "0101"), ("0001", "1100"), ("0100", "0111"), ("0110", "1010")),
    (("0001", "0010"), ("1011", "0100"), ("0101", "0110"), ("0111", "1100")),
)


def _args(xs):
    return tuple(sorted(map(repr, xs)))


class MemoAuxOther(unittest.TestCase):
    def test_hand_answers(self):
        items = factory()
        self.assertIsInstance(items, tuple)
        self.assertEqual(len(items), 32)
        for item, expected in zip(items, _KEY, strict=True):
            self.assertIsInstance(item, tuple)
            name, pair, *inputs = item
            self.assertIsInstance(pair, tuple)
            self.assertEqual(len(pair), 2)
            self.assertEqual(len(inputs), 4)
            for args, answers in zip(inputs, expected, strict=True):
                with self.subTest(task=name, call=args):
                    self.assertIs(type(args), tuple)
                    self.assertEqual(
                        tuple(repr(fn(*args)) for fn in pair), tuple(map(repr, answers))
                    )

    def test_display_constraints(self):
        for name, pair, *inputs in factory():
            with self.subTest(task=name):
                outputs = [fn(*args) for args in inputs for fn in pair]
                self.assertEqual(len(set(map(repr, outputs))), 8)
                self.assertEqual(len(set(map(type, outputs))), 1)
                self.assertEqual(len({len(repr(obj)) for obj in outputs}), 1)
                for args in inputs:
                    self.assertLessEqual(len(repr(args)), 28)
                for result in outputs:
                    self.assertLessEqual(len(repr(result)), 18)
                for value in (*inputs, *outputs):
                    self.assertTrue(repr(value).isascii() and repr(value).isprintable())
                    self.assertEqual(repr(value), repr(ast.literal_eval(repr(value))))

    def test_disjoint_names_and_arguments(self):
        names = {item[0] for item in factory()}
        inputs = {_args(x) for item in factory() for x in item[2:]}
        self.assertEqual(len(names), 32)
        self.assertEqual(len(inputs), 128)
        self.assertTrue(all(s and s.isascii() and s.isprintable() for s in names))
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
            "memofit_other",
            "memoprobe_order",
            "memoprobe_other",
            "memojoin_order",
            "memojoin_other",
        ):
            with self.subTest(module=prefix):
                module = import_module("rtm_repair_" + prefix)
                if prefix.startswith("memojoin"):
                    others = module.factory()
                    labels = {task[0] for task in others}
                    calls = {_args(args) for task in others for args in task[2:]}
                elif prefix.startswith("memoprobe"):
                    others = module.factory()
                    labels = {label for task in others for label in task[0]}
                    calls = {_args(args) for task in others for args in task[2:]}
                else:
                    others = module.entries()
                    labels = {label for task in others for label in task[:2]}
                    calls = {
                        _args(ast.literal_eval(r[0]))
                        for task in others
                        for r in task[2:]
                    }
                self.assertFalse(names & labels)
                self.assertFalse(inputs & calls)
