"""R7656. Worked solutions and separation from the previous fourteen panels."""

import ast
import unittest
from importlib import import_module

from rtm_repair_memonumeric_other import factory

_KEY = (
    ((375, 411), (595, 661), (189, 217), (360, 400)),
    ((256, 328), (285, 185), (351, 396), (342, 270)),
    ((265, 270), (192, 184), (330, 294), (233, 210)),
    ((50, 49), (66, 65), (46, 45), (71, 70)),
    ((59, 62), (63, 54), (70, 76), (64, 60)),
    ((546, 481), (496, 432), (583, 506), (392, 350)),
    ((215, 190), (205, 195), (251, 224), (165, 150)),
    (("011", "317"), ("121", "137"), ("251", "219"), ("348", "026")),
    ((35, 49), (39, 51), (50, 70), (65, 89)),
    ((396, 450), (473, 395), (345, 390), (456, 420)),
    ((600, 240), (180, 450), (363, 605), (465, 279)),
    ((45, 46), (21, 22), (35, 36), (24, 25)),
    ((547, 576), (478, 494), (386, 408), (515, 560)),
    (
        ("2025-02-28", "2025-03-01"),
        ("2024-02-29", "2024-03-01"),
        ("2023-12-31", "2024-01-01"),
        ("2026-09-30", "2026-10-01"),
    ),
    (
        ("2026-01-05", "2026-01-09"),
        ("2026-03-30", "2026-04-03"),
        ("2026-03-09", "2026-03-13"),
        ("2026-02-16", "2026-02-20"),
    ),
    (
        ("01:15:03", "01:00:03"),
        ("02:33:05", "02:02:17"),
        ("00:41:08", "00:33:02"),
        ("01:47:01", "01:25:19"),
    ),
    ((324, 432), (492, 656), (228, 304), (408, 544)),
    ((3969, 4320), (7497, 8160), (2646, 2880), (5292, 5760)),
    ((1955, 2035), (3200, 3330), (1560, 1620), (2455, 2555)),
    (("325m", "650m"), ("225m", "450m"), ("425m", "850m"), ("275m", "550m")),
    ((220, 195), (229, 196), (211, 173), (260, 245)),
    ((71, 84), (55, 62), (43, 58), (66, 94)),
    ((522, 427), (690, 608), (414, 333), (622, 519)),
    ((24, 25), (20, 22), (32, 33), (26, 27)),
    (
        ((37, 49), (45, 57)),
        ((67, 26), (83, 42)),
        ((57, 83), (67, 93)),
        ((21, 64), (35, 78)),
    ),
    (
        ((42, 53), (73, 81)),
        ((37, 41), (77, 80)),
        ((51, 38), (85, 66)),
        ((34, 36), (71, 65)),
    ),
    (
        ((35, 56), (36, 53)),
        ((59, 30), (47, 39)),
        ((66, 37), (60, 42)),
        ((33, 61), (45, 49)),
    ),
    (
        ((368, 23), (374, 17)),
        ((570, 19), (558, 31)),
        ((231, 21), (240, 12)),
        ((416, 16), (405, 27)),
    ),
    (
        ("EUR 54.60", "54,60 EUR"),
        ("EUR 91.35", "91,35 EUR"),
        ("EUR 12.78", "12,78 EUR"),
        ("EUR 74.32", "74,32 EUR"),
    ),
    (
        ("124d22E", "124d22W"),
        ("038d29W", "038d29E"),
        ("142d17W", "142d17E"),
        ("053d35E", "053d35W"),
    ),
    (("00748", "--748"), ("00091", "---91"), ("06205", "-6205"), ("00386", "--386")),
    (
        ("#B42DEB", "#b42deb"),
        ("#1FD160", "#1fd160"),
        ("#FE9B17", "#fe9b17"),
        ("#4D22AA", "#4d22aa"),
    ),
)


def _args(xs):
    return tuple(sorted(map(repr, xs)))


class MemoNumericOther(unittest.TestCase):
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
        ):
            with self.subTest(module=prefix):
                module = import_module("rtm_repair_" + prefix)
                if prefix.startswith(("memojoin", "memoaux")):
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
