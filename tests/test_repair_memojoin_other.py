"""R7623. Hand-computed checks for two calls on each of two tools."""

import ast
import unittest
from importlib import import_module

from rtm_repair_memojoin_other import factory
from rtm_repair_memopos_feature import paired

_KEY = (
    ((250, 312), (350, 288), (252, 208), (216, 324)),
    ((416, 420), (315, 216), (476, 495), (475, 264)),
    ((112, 476), (140, 644), (133, 623), (168, 840)),
    ((150, 250), (360, 216), (300, 600), (588, 196)),
    (
        ((12, 45), (45, 12)),
        ((63, 27), (27, 63)),
        ((36, 51), (51, 36)),
        ((74, 16), (16, 74)),
    ),
    (
        ((35, 75), (51, 59)),
        ((47, 42), (69, 20)),
        ((68, 34), (86, 16)),
        ((24, 91), (34, 81)),
    ),
    (
        ((21, 32), (49, 53)),
        ((29, 14), (72, 54)),
        ((16, 16), (83, 57)),
        ((17, 17), (52, 88)),
    ),
    (
        ((3, 2, 5), (1, 0, 7)),
        ((3, 1, 2), (4, 0, 1)),
        ((4, 1, 3), (5, 0, 2)),
        ((4, 3, 1), (5, 2, 0)),
    ),
    (("13:17", "17:54"), ("16:27", "27:45"), ("19:33", "33:22"), ("21:41", "41:36")),
    (
        ("<leaf/>", "</leaf>"),
        ("<path/>", "</path>"),
        ("<node/>", "</node>"),
        ("<line/>", "</line>"),
    ),
    (
        ("ana@uw", "uw/ana"),
        ("jim@ny", "ny/jim"),
        ("rae@sf", "sf/rae"),
        ("ken@la", "la/ken"),
    ),
    (("75%", "25%"), ("30%", "70%"), ("56%", "44%"), ("40%", "60%")),
    (("eiroi", "uarea"), ("odiel", "edaul"), ("iesil", "ausal"), ("eadou", "uodei")),
    (
        ("*amber", "a*mber"),
        ("pi*ano", "pia*no"),
        ("tri*al", "tria*l"),
        ("ton*al", "tona*l"),
    ),
    (
        ("hot*red-ink", "hot red*ink"),
        ("dog-ear*tag", "dog*ear tag"),
        ("sky*lab.net", "sky lab*net"),
        ("cap:toy*car", "cap*toy car"),
    ),
    (("ytrr", "reww"), ("uity", "tyer"), ("eotr", "quew"), ("topy", "euir")),
)


def _args(xs):
    return tuple(sorted(map(repr, xs)))


class MemoJoinOther(unittest.TestCase):
    def test_hand_answers(self):
        items = factory()
        self.assertIsInstance(items, tuple)
        self.assertEqual(len(items), 16)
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

    def test_width_and_features(self):
        for name, pair, *inputs in factory():
            with self.subTest(task=name):
                outputs = [fn(*args) for args in inputs for fn in pair]
                self.assertEqual(len(set(map(repr, outputs))), 8)
                self.assertEqual(len(set(map(type, outputs))), 1)
                self.assertEqual(len({len(repr(obj)) for obj in outputs}), 1)
            for args in inputs:
                with self.subTest(task=name, call=args):
                    x = repr(args)
                    a, b = (repr(fn(*args)) for fn in pair)
                    self.assertLessEqual(len(x), 28)
                    self.assertLessEqual(max(len(a), len(b)), 18)
                    for literal in (x, a, b):
                        self.assertTrue(literal.isascii() and literal.isprintable())
                        self.assertEqual(literal, repr(ast.literal_eval(literal)))
                    for left, right in zip(paired(x, a), paired(x, b), strict=True):
                        self.assertTrue((left != right).any())
                        self.assertAlmostEqual(float(left @ left), 1.0)
                        self.assertAlmostEqual(float(right @ right), 1.0)

    def test_disjoint_names_and_arguments(self):
        names = {item[0] for item in factory()}
        inputs = {_args(x) for item in factory() for x in item[2:]}
        self.assertEqual(len(names), 16)
        self.assertEqual(len(inputs), 64)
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
        ):
            with self.subTest(module=prefix):
                module = import_module("rtm_repair_" + prefix)
                if prefix.startswith("memoprobe"):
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
