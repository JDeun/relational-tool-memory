"""R7771. Independent answers, display constraints and prior task separation."""

import ast
import unittest
from importlib import import_module

from rtm_repair_memoeditmap_other import factory

_KEY = (
    ((34650, 33670), (38400, 36320), (47000, 45560), (55575, 54525)),
    ((33600, 52500), (30912, 48300), (36400, 56875), (48960, 76500)),
    ((40000, 32000), (48600, 43200), (46200, 36960), (47520, 41580)),
    ((64000, 57554), (51000, 41624), (78000, 66280), (43000, 38898)),
    ((47520, 45320), (57800, 54230), (66700, 61640), (39240, 37800)),
    ((41500, 48000), (39000, 44100), (63800, 70000), (53300, 66080)),
    ((38400, 24760), (54200, 28300), (59980, 36040), (53960, 43880)),
    ((49950, 50500), (50400, 51400), (39950, 41830), (58280, 58930)),
    ((26640, 30240), (42550, 48300), (31820, 36120), (20720, 23520)),
    ((25900, 20560), (38400, 32240), (47500, 28840), (38700, 28600)),
    ((22340, 25840), (37900, 44400), (38850, 44100), (37550, 42350)),
    ((36720, 36000), (38640, 37800), (60192, 59760), (24120, 23450)),
    ((46000, 47104), (73000, 74752), (58000, 59392), (29000, 29696)),
    ((37632, 32256), (45220, 37240), (45632, 39680), (43680, 39648)),
    ((19970, 22175), (34440, 39300), (24760, 27550), (49020, 56550)),
    ((42336, 30240), (46368, 33120), (46200, 33000), (45696, 32640)),
    (
        ("01824pcs", "072x+024"),
        ("00937pcs", "058x+009"),
        ("02569pcs", "053x+025"),
        ("04173pcs", "049x+057"),
    ),
    (
        ("0639ct", "0241ct"),
        ("0877ct", "0165ct"),
        ("0574ct", "0423ct"),
        ("0959ct", "0447ct"),
    ),
    (
        ("0077pc", "0075pc"),
        ("0099pc", "0102pc"),
        ("0088pc", "0090pc"),
        ("0117pc", "0119pc"),
    ),
    (
        ("0569ea", "0889ea"),
        ("0540ea", "0950ea"),
        ("0595ea", "0855ea"),
        ("0684ea", "1204ea"),
    ),
    (
        ("2027-07-31", "2027-08-02"),
        ("2032-12-31", "2033-01-03"),
        ("2036-02-29", "2036-03-03"),
        ("2028-09-30", "2028-10-02"),
    ),
    (
        ("2031-02-10", "2031-02-03"),
        ("2028-03-14", "2028-03-07"),
        ("2033-01-16", "2033-01-09"),
        ("2025-06-28", "2025-06-21"),
    ),
    (
        ("08/19/2027", "19/08/2027"),
        ("02/23/2034", "23/02/2034"),
        ("05/12/2030", "12/05/2030"),
        ("09/04/2025", "04/09/2025"),
    ),
    (
        ("2026-041", "2026W072"),
        ("2030-190", "2030W282"),
        ("2028-092", "2028W136"),
        ("2032-075", "2032W121"),
    ),
    (
        ("014min", "015min"),
        ("038min", "040min"),
        ("054min", "055min"),
        ("018min", "020min"),
    ),
    (
        ("07h55m", "07h20m"),
        ("08h10m", "07h50m"),
        ("07h15m", "06h30m"),
        ("07h00m", "06h05m"),
    ),
    (("0408m", "0405m"), ("0564m", "0570m"), ("0756m", "0750m"), ("0516m", "0525m")),
    (
        ("59h32m", "02d11h"),
        ("41h35m", "01d17h"),
        ("85h55m", "03d13h"),
        ("32h08m", "01d08h"),
    ),
    (
        ("023500m2", "28105yd2"),
        ("041000m2", "49035yd2"),
        ("012800m2", "15308yd2"),
        ("036400m2", "43534yd2"),
    ),
    (("034 g", "051 g"), ("046 g", "069 g"), ("038 g", "057 g"), ("052 g", "078 g")),
    (
        ("0914.4mm", "0360.0mm"),
        ("1346.2mm", "0530.0mm"),
        ("2336.8mm", "0920.0mm"),
        ("1879.6mm", "0740.0mm"),
    ),
    (
        ("039can", "038can"),
        ("057can", "056can"),
        ("030can", "029can"),
        ("048can", "047can"),
    ),
)


def _args(xs):
    return tuple(sorted(map(repr, xs)))


class MemoEditMapOther(unittest.TestCase):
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
                    self.assertLessEqual(len(repr(args)), 24)
                for result in outputs:
                    self.assertLessEqual(len(repr(result)), 16)
                    self.assertGreaterEqual(len(str(result)), 5)
                for value in (*inputs, *outputs):
                    self.assertTrue(repr(value).isascii() and repr(value).isprintable())
                    self.assertEqual(repr(value), repr(ast.literal_eval(repr(value))))

    def test_disjoint_names_and_arguments(self):
        names = {item[0] for item in factory()}
        inputs = {_args(x) for item in factory() for x in item[2:]}
        self.assertEqual(len(names), 32)
        self.assertEqual(len(inputs), 128)
        self.assertTrue(
            all(s.startswith("en ") and s.isascii() and s.isprintable() for s in names)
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
            "memocontext_order",
            "memocontext_other",
            "memoresidual_order",
            "memoresidual_other",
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
                        "memocontext",
                        "memoresidual",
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
