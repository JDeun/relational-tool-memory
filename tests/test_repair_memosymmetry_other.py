"""R7671. Hand-worked outputs and disjoint arguments for the numerical tasks."""

import ast
import unittest
from importlib import import_module

from rtm_repair_memosymmetry_other import factory

_KEY = (
    ((523, 540), (286, 300), (654, 680), (405, 424)),
    ((114, 117), (341, 342), (249, 252), (325, 336)),
    ((502, 713), (293, 441), (611, 859), (513, 698)),
    ((35, 45), (24, 31), (42, 28), (49, 36)),
    ((24, 20), (19, 16), (32, 27), (36, 30)),
    ((429, 360), (428, 368), (544, 462), (625, 540)),
    ((28, 25), (32, 30), (18, 20), (50, 54)),
    ((33, 40), (48, 28), (42, 47), (22, 32)),
    ((108, 165), (139, 210), (136, 237), (121, 200)),
    ((36, 54), (45, 60), (42, 63), (50, 75)),
    (
        ("2026-01-13", "2026-01-15"),
        ("2026-03-30", "2026-04-01"),
        ("2026-04-29", "2026-05-01"),
        ("2026-03-02", "2026-03-06"),
    ),
    (("17:00", "17:15"), ("21:13", "21:28"), ("09:30", "09:45"), ("00:55", "01:10")),
    ((500, 250), (312, 156), (800, 400), (666, 333)),
    ((574, 861), (326, 489), (618, 927), (414, 621)),
    ((60, 30), (29, 15), (76, 38), (48, 24)),
    ((1460, 1472), (1380, 1392), (8960, 8972), (1240, 1252)),
    ((23, 17), (14, 27), (32, 19), (25, 37)),
    ((38400, 48000), (42000, 54000), (32400, 37800), (44100, 54600)),
    ((38, 72), (42, 84), (40, 65), (30, 36)),
    ((216, 234), (315, 357), (336, 350), (260, 377)),
    ((80, 73), (79, 86), (90, 84), (69, 75)),
    ((54, 18), (56, 45), (57, 38), (67, 21)),
    ((828, 977), (560, 673), (769, 663), (799, 922)),
    ((75, 60), (79, 87), (82, 66), (96, 80)),
    (
        ((45, 50), (63, 65)),
        ((88, 48), (39, 58)),
        ((38, 45), (70, 72)),
        ((23, 90), (79, 40)),
    ),
    (
        ((306, 216), (408, 288)),
        ((372, 264), (496, 352)),
        ((480, 360), (640, 480)),
        ((213, 294), (284, 392)),
    ),
    (
        ((22, 36), (25, 31)),
        ((15, 23), (16, 21)),
        ((25, 37), (34, 27)),
        ((13, 33), (17, 25)),
    ),
    (
        ((56, 38), (41, 53)),
        ((64, 33), (53, 44)),
        ((61, 48), (30, 79)),
        ((47, 69), (78, 38)),
    ),
    (
        ("-13.85", "13.85-"),
        ("-70.46", "70.46-"),
        ("-52.90", "52.90-"),
        ("-28.19", "28.19-"),
    ),
    (
        ("f/2.8 50mm", "50mm f/2.8"),
        ("f/1.8 85mm", "85mm f/1.8"),
        ("f/4.0 24mm", "24mm f/4.0"),
        ("f/1.4 35mm", "35mm f/1.4"),
    ),
    (("03:30", "02:48"), ("04:25", "03:32"), ("03:05", "02:28"), ("05:45", "04:36")),
    (
        ("$45.78", "$46.32"),
        ("$78.85", "$79.55"),
        ("$18.09", "$18.37"),
        ("$68.75", "$70.25"),
    ),
)


def _args(xs):
    return tuple(sorted(map(repr, xs)))


class MemoSymmetryOther(unittest.TestCase):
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
            "memoaux_order",
            "memoaux_other",
            "memonumeric_order",
            "memonumeric_other",
        ):
            with self.subTest(module=prefix):
                module = import_module("rtm_repair_" + prefix)
                if prefix.startswith(("memojoin", "memoaux", "memonumeric")):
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
