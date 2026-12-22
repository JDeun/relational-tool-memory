"""R7719 hand-checked answers, independent inputs and display constraints."""

import ast
import unittest
from importlib import import_module

from rtm_repair_memoselective_other import factory

_KEY = (
    ((142, 126), (147, 129), (164, 149), (156, 132)),
    ((195, 180), (315, 300), (150, 120), (270, 240)),
    ((32, 19), (23, 14), (41, 25), (36, 22)),
    ((480, 434), (750, 782), (560, 491), (315, 270)),
    ((70, 41), (65, 39), (80, 44), (50, 33)),
    ((640, 300), (450, 410), (725, 475), (780, 495)),
    ((650, 520), (480, 408), (845, 760), (575, 506)),
    ((24, 34), (22, 26), (32, 30), (36, 45)),
    ((26, 28), (37, 43), (32, 36), (56, 54)),
    ((198, 143), (234, 142), (210, 173), (264, 200)),
    ((294, 399), (234, 378), (355, 435), (288, 750)),
    ((57, 33), (69, 27), (58, 39), (88, 55)),
    ((696, 629), (675, 597), (627, 582), (686, 577)),
    ((508, 610), (456, 521), (824, 921), (587, 694)),
    ((20, 19), (28, 27), (15, 14), (33, 32)),
    ((506, 418), (540, 452), (680, 482), (720, 650)),
    ((24, 30), (35, 25), (19, 38), (42, 28)),
    ((32, 68), (29, 72), (34, 81), (23, 67)),
    ((36, 82), (33, 47), (34, 74), (26, 32)),
    ((36, 14), (40, 20), (45, 30), (38, 18)),
    ((227, 454), (166, 331), (322, 643), (401, 800)),
    ((20, 34), (24, 37), (25, 36), (32, 55)),
    ((213, 599), (255, 705), (197, 548), (320, 583)),
    ((570, 665), (436, 556), (475, 557), (445, 655)),
    ((16, 26), (29, 48), (18, 33), (32, 62)),
    ((540, 180), (429, 286), (215, 430), (460, 230)),
    ((695, 395), (684, 558), (631, 286), (466, 322)),
    ((416, 310), (320, 232), (579, 525), (461, 398)),
    (("08:15", "08.25"), ("12:43", "12.72"), ("04:47", "04.78"), ("15:34", "15.57")),
    (
        ("2027-04", "2027-Q2"),
        ("2024-11", "2024-Q4"),
        ("2028-08", "2028-Q3"),
        ("2022-02", "2022-Q1"),
    ),
    (("46.29", "42.18"), ("75.10", "68.80"), ("19.45", "16.95"), ("82.90", "72.95")),
    (
        ("060deg", "222deg"),
        ("210deg", "264deg"),
        ("270deg", "102deg"),
        ("300deg", "048deg"),
    ),
)


def _args(xs):
    return tuple(sorted(map(repr, xs)))


class MemoSelectiveOther(unittest.TestCase):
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
            "memopolar_order",
            "memopolar_other",
        ):
            with self.subTest(module=prefix):
                module = import_module("rtm_repair_" + prefix)
                if prefix.startswith(
                    (
                        "memojoin",
                        "memoaux",
                        "memonumeric",
                        "memosymmetry",
                        "memofactor",
                        "memopolar",
                    )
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
