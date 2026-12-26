"""R7737. Hand-calculated answers and separation from earlier task generators."""

import ast
import unittest
from importlib import import_module

from rtm_repair_memocontext_other import factory

_KEY = (
    ((333, 120), (375, 135), (433, 156), (500, 180)),
    ((768, 496), (684, 456), (676, 533), (861, 567)),
    ((150, 187), (180, 252), (152, 228), (198, 282)),
    ((28, 62), (32, 72), (30, 63), (31, 78)),
    ((432, 216), (312, 156), (390, 195), (577, 289)),
    ((540, 396), (714, 632), (462, 730), (756, 288)),
    ((2208, 3312), (4032, 6048), (1824, 2736), (3360, 5040)),
    ((438, 584), (376, 470), (276, 828), (416, 312)),
    ((26, 68), (18, 63), (35, 42), (23, 75)),
    ((80, 60), (70, 52), (75, 50), (87, 72)),
    ((240, 720), (250, 750), (180, 792), (210, 840)),
    ((72, 61), (55, 40), (70, 60), (63, 46)),
    ((621, 576), (567, 495), (535, 493), (805, 747)),
    ((294, 350), (285, 361), (348, 396), (546, 630)),
    ((172, 474), (205, 766), (158, 730), (356, 688)),
    ((210, 360), (204, 340), (180, 450), (182, 312)),
    ((608, 304), (950, 475), (392, 196), (732, 366)),
    ((24, 13), (30, 23), (28, 21), (43, 16)),
    ((192, 144), (384, 288), (544, 408), (272, 204)),
    ((513, 648), (462, 672), (357, 420), (684, 720)),
    ((308, 240), (238, 180), (338, 264), (532, 442)),
    ((448, 256), (329, 188), (623, 356), (245, 140)),
    ((500, 200), (560, 210), (480, 240), (800, 400)),
    ((270, 172), (313, 242), (500, 211), (224, 126)),
    (("D072", "D294"), ("D324", "D041"), ("D152", "D214"), ("D199", "D166")),
    (
        ("2028-02-29", "2028-03-01"),
        ("2028-01-03", "2028-01-04"),
        ("2030-07-07", "2030-07-08"),
        ("2026-10-03", "2026-10-04"),
    ),
    (
        ("2033P02", "2032P08"),
        ("2031P09", "2031P03"),
        ("2034P12", "2034P06"),
        ("2029P05", "2028P11"),
    ),
    (
        ("2028-02-29 15Z", "2028-03-01 03Z"),
        ("2029-12-31 20Z", "2030-01-01 08Z"),
        ("2027-07-15 17Z", "2027-07-16 05Z"),
        ("2026-04-30 21Z", "2026-05-01 09Z"),
    ),
    (
        ("3k128m", "03128m"),
        ("5k720m", "05720m"),
        ("7k468m", "07468m"),
        ("1k845m", "01845m"),
    ),
    (
        ("I472E236", "G708N236"),
        ("I640E087", "G727N553"),
        ("I305E144", "G449N161"),
        ("I559E271", "G830N288"),
    ),
    (
        ("14y24i", "44f00i"),
        ("07y15i", "22f03i"),
        ("26y17i", "79f05i"),
        ("11y22i", "34f10i"),
    ),
    (
        ("A12R08", "BIN272"),
        ("A24R17", "BIN569"),
        ("A06R21", "BIN141"),
        ("A31R04", "BIN724"),
    ),
)


def _args(xs):
    return tuple(sorted(map(repr, xs)))


class MemoContextOther(unittest.TestCase):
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
            "memoselective_order",
            "memoselective_other",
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
                        "memoselective",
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
