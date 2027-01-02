"""R7753. Hand-calculated outputs, lengths and cross-panel uniqueness."""

import ast
import unittest
from importlib import import_module

from rtm_repair_memoresidual_other import factory

_KEY = (
    ((29400, 24000), (36120, 27900), (24910, 21000), (29080, 22400)),
    ((34000, 36440), (33600, 35700), (47400, 51720), (32280, 33750)),
    ((24000, 28800), (30000, 32000), (25200, 28000), (42000, 48000)),
    ((18500, 33800), (26000, 38400), (21000, 39900), (42600, 58700)),
    ((28280, 28688), (27090, 28115), (23322, 23772), (39050, 39806)),
    ((46800, 23400), (79200, 39600), (57600, 28800), (68400, 34200)),
    ((25920, 35280), (28080, 41580), (36000, 55296), (46440, 73872)),
    ((26400, 52800), (25200, 50400), (35520, 71040), (38700, 77400)),
    ((31500, 31150), (29700, 29070), (46800, 46120), (35200, 35020)),
    ((18625, 37250), (37375, 74750), (31700, 63400), (24650, 49300)),
    ((24050, 25160), (40180, 41000), (55650, 56700), (52200, 53280)),
    ((348000, 336000), (546000, 528000), (295200, 288000), (774000, 768000)),
    ((15750, 24600), (23100, 37500), (18400, 34650), (23125, 29725)),
    ((73200, 66800), (80100, 72900), (67000, 62850), (59350, 53850)),
    ((47500, 35625), (70560, 52920), (62400, 46800), (63900, 47925)),
    ((51744, 43472), (60800, 48488), (45360, 41538), (64800, 54528)),
    ((14050, 39050), (16910, 47080), (24100, 53500), (16960, 53660)),
    ((41600, 37440), (63000, 47250), (55440, 41580), (60750, 54000)),
    ((44100, 42660), (47120, 45410), (48240, 46512), (55250, 54080)),
    ((11740, 28300), (19440, 37920), (15175, 48550), (19530, 40320)),
    (
        ("00675ct", "07290ct"),
        ("01420ct", "10224ct"),
        ("00825ct", "14850ct"),
        ("01960ct", "08820ct"),
    ),
    (
        ("48206-0", "48206-6"),
        ("73142-7", "73142-2"),
        ("20651-4", "20651-5"),
        ("91483-5", "91483-0"),
    ),
    (
        ("R08C14", "R04C12"),
        ("R12C11", "R15C15"),
        ("R12C14", "R10C10"),
        ("R15C12", "R16C21"),
    ),
    (("1520W", "0988W"), ("2380W", "1071W"), ("0960W", "0816W"), ("1140W", "0798W")),
    (("11:10", "12:00"), ("15:25", "16:55"), ("09:08", "09:48"), ("13:22", "14:22")),
    (("08:15", "16:45"), ("09:45", "19:15"), ("07:30", "17:30"), ("10:15", "18:00")),
    (
        ("2029-01-05", "2028-12-25"),
        ("2028-02-29", "2028-02-18"),
        ("2031-06-09", "2031-05-29"),
        ("2027-09-29", "2027-09-18"),
    ),
    (
        ("2030-07-01", "2030-07-29"),
        ("2032-02-02", "2032-02-23"),
        ("2026-11-02", "2026-11-30"),
        ("2028-05-01", "2028-05-29"),
    ),
    (
        ("000043 g", "43000 mg"),
        ("000016 g", "16000 mg"),
        ("000082 g", "82000 mg"),
        ("000065 g", "65000 mg"),
    ),
    (
        ("085:048", "100:056"),
        ("008:005", "100:062"),
        ("004:003", "100:075"),
        ("005:003", "100:060"),
    ),
    (("0390s", "0195s"), ("0300s", "0150s"), ("0336s", "0168s"), ("0330s", "0165s")),
    (
        ("078+13", "031+23"),
        ("146+18", "058+38"),
        ("281+09", "112+29"),
        ("214+04", "085+34"),
    ),
)


def _args(xs):
    return tuple(sorted(map(repr, xs)))


class MemoResidualOther(unittest.TestCase):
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
            all(s.startswith("rn ") and s.isascii() and s.isprintable() for s in names)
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
