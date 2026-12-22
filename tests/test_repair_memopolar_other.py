"""R7704 hand-checked outputs, display widths and past-panel separation."""

import ast
import unittest
from importlib import import_module

from rtm_repair_memopolar_other import factory

_KEY = (
    ((400, 424), (640, 719), (352, 367), (550, 599)),
    ((32, 14), (17, 37), (28, 57), (31, 23)),
    ((588, 581), (290, 275), (762, 751), (433, 409)),
    ((16, 15), (36, 35), (13, 12), (33, 32)),
    ((39, 91), (33, 77), (24, 36), (28, 42)),
    ((30, 45), (22, 33), (25, 44), (46, 68)),
    ((213, 181), (218, 174), (229, 202), (357, 344)),
    ((51, 84), (26, 66), (60, 93), (36, 78)),
    ((595, 630), (480, 529), (726, 793), (728, 755)),
    ((58, 57), (64, 63), (67, 66), (61, 60)),
    ((233, 624), (213, 711), (304, 308), (269, 493)),
    ((476, 402), (388, 382), (720, 311), (565, 589)),
    ((330, 550), (380, 665), (360, 540), (390, 702)),
    ((447, 351), (457, 334), (370, 331), (373, 243)),
    ((462, 651), (289, 476), (656, 720), (646, 884)),
    ((174, 714), (532, 756), (348, 798), (257, 608)),
    (("2.6.4", "2.7.0"), ("7.1.5", "7.2.0"), ("3.4.9", "3.5.0"), ("1.7.3", "1.8.0")),
    (
        ("v2.6-pre14", "v2.6-dev14"),
        ("v4.1-pre27", "v4.1-dev27"),
        ("v5.3-pre59", "v5.3-dev59"),
        ("v1.8-pre38", "v1.8-dev38"),
    ),
    (("B4095", "B0FFF"), ("B1234", "B04D2"), ("B8191", "B1FFF"), ("B6144", "B1800")),
    (
        ("part-01", "part-02"),
        ("part-18", "part-19"),
        ("part-07", "part-08"),
        ("part-05", "part-06"),
    ),
    ((46, 82), (55, 71), (32, 66), (75, 92)),
    ((58, 45), (50, 69), (64, 36), (71, 32)),
    ((80, 86), (70, 90), (81, 75), (55, 74)),
    ((41, 54), (62, 25), (27, 64), (38, 60)),
    (
        ((32, 47), (13, 47)),
        ((36, 18), (22, 18)),
        ((41, 29), (17, 29)),
        ((34, 55), (28, 55)),
    ),
    ((118, 138), (228, 252), (176, 208), (330, 370)),
    ((441, 210), (729, 351), (256, 120), (529, 253)),
    ((75, 79), (81, 84), (73, 76), (80, 85)),
    ((15, 13), (27, 25), (18, 16), (31, 29)),
    ((336, 525), (510, 646), (299, 403), (378, 540)),
    ((405, 725), (436, 788), (483, 768), (490, 847)),
    ((40, 70), (36, 54), (45, 63), (44, 66)),
)


def _args(xs):
    return tuple(sorted(map(repr, xs)))


class MemoPolarOther(unittest.TestCase):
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
            "memosymmetry_order",
            "memosymmetry_other",
            "memofactor_order",
            "memofactor_other",
        ):
            with self.subTest(module=prefix):
                module = import_module("rtm_repair_" + prefix)
                if prefix.startswith(
                    ("memojoin", "memoaux", "memonumeric", "memosymmetry", "memofactor")
                ):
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
