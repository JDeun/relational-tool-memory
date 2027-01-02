"""Hand-worked answers and blind separation checks for R7686 numerical tasks."""

import ast
import unittest
from importlib import import_module

from rtm_repair_memofactor_other import factory

_KEY = (
    ((78, 12), (55, 10), (91, 13), (66, 11)),
    ((40, 24), (27, 37), (49, 15), (16, 48)),
    ((32, 26), (47, 38), (29, 22), (41, 34)),
    ((40, 47), (36, 46), (43, 53), (48, 58)),
    ((224, 315), (228, 399), (345, 598), (264, 330)),
    ((144, 216), (240, 360), (480, 960), (336, 504)),
    ((126, 256), (330, 562), (120, 176), (220, 299)),
    ((45, 46), (36, 69), (66, 70), (55, 23)),
    ((55, 35), (26, 70), (36, 28), (33, 45)),
    ((152, 148), (160, 158), (198, 194), (176, 174)),
    ((23, 19), (32, 26), (48, 37), (36, 30)),
    ((327, 435), (546, 654), (246, 354), (450, 558)),
    ((128, 171), (288, 382), (256, 341), (512, 683)),
    ((145, 195), (208, 148), (213, 197), (142, 178)),
    ((144, 240), (150, 245), (126, 237), (165, 247)),
    ((20, 41), (12, 25), (30, 60), (17, 35)),
    ((180, 175), (240, 200), (120, 128), (300, 270)),
    ((80, 95), (65, 92), (90, 88), (68, 85)),
    ((381, 416), (553, 532), (306, 348), (414, 334)),
    ((26, 55), (16, 53), (32, 70), (20, 68)),
    ((429, 759), (364, 562), (688, 471), (488, 162)),
    ((616, 264), (850, 150), (624, 336), (540, 360)),
    ((600, 500), (540, 450), (720, 640), (570, 470)),
    ((28, 36), (46, 49), (37, 40), (66, 60)),
    ((13, 72), (10, 63), (11, 70), (12, 66)),
    (
        ("029deg", "331deg"),
        ("152deg", "208deg"),
        ("156deg", "204deg"),
        ("062deg", "298deg"),
    ),
    ((75, 60), (41, 38), (29, 28), (53, 47)),
    ((513, 448), (709, 655), (420, 339), (620, 527)),
    (("C4", "C3"), ("A4", "A3"), ("B2", "B1"), ("F5", "F4")),
    (("39+10", "15+34"), ("80+09", "32+09"), ("54+15", "21+39"), ("63+05", "25+13")),
    (
        ("51 +/- 6", "[45, 57]"),
        ("82 +/- 3", "[79, 85]"),
        ("37 +/- 8", "[29, 45]"),
        ("64 +/- 4", "[60, 68]"),
    ),
    (("01:34", "02:21"), ("01:50", "02:45"), ("02:40", "04:00"), ("02:54", "04:21")),
)


def _args(xs):
    return tuple(sorted(map(repr, xs)))


class MemoFactorOther(unittest.TestCase):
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
        ):
            with self.subTest(module=prefix):
                module = import_module("rtm_repair_" + prefix)
                if prefix.startswith(
                    ("memojoin", "memoaux", "memonumeric", "memosymmetry")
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
