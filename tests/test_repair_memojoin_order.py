"""R7623. Manual results, independent operation order and feature checks."""

import ast
import unittest
from collections import Counter

import numpy as np
from rtm_repair_apimemo_numeric import entries as first_numeric
from rtm_repair_apimemo_text import entries as first_text
from rtm_repair_memobind_numeric import entries as third_numeric
from rtm_repair_memobind_text import entries as third_text
from rtm_repair_memobranch_order import entries as fifth_order
from rtm_repair_memobranch_other import entries as fifth_other
from rtm_repair_memocenter_order import entries as eighth_order
from rtm_repair_memocenter_other import entries as eighth_other
from rtm_repair_memofeedback_order import entries as seventh_order
from rtm_repair_memofeedback_other import entries as seventh_other
from rtm_repair_memofit_order import entries as eleventh_order
from rtm_repair_memofit_other import entries as eleventh_other
from rtm_repair_memofrozen_order import entries as sixth_order
from rtm_repair_memofrozen_other import entries as sixth_other
from rtm_repair_memojoin_order import factory
from rtm_repair_memolearn_numeric import entries as second_numeric
from rtm_repair_memolearn_text import entries as second_text
from rtm_repair_memopos_control import entries as fourth_control
from rtm_repair_memopos_feature import paired
from rtm_repair_memopos_sequence import entries as fourth_sequence
from rtm_repair_memoselect_order import entries as ninth_order
from rtm_repair_memoselect_other import entries as ninth_other
from rtm_repair_memosigned_order import entries as tenth_order
from rtm_repair_memosigned_other import entries as tenth_other

# Each row follows the left past, left query, right past, right query order.
EXPECTED = (
    (("sdbd", "inol"), ("tedk", "akro"), ("rdrn", "inat"), ("fhrd", "onoa")),
    (("ppfi", "mrsg"), ("blst", "kfme"), ("siri", "wdtf"), ("lsox", "nnne")),
    (("afte", "caea"), ("ilwo", "sioo"), ("awgl", "dalo"), ("eswo", "deor")),
    (("bair", "beau"), ("cays", "towo"), ("rest", "grei"), ("amok", "firo")),
    (("lfbs", "eaud"), ("fgtd", "rooa"), ("geph", "atat"), ("dmbt", "ruea")),
    (("ralen", "tuvip"), ("baach", "cebin"), ("cadae", "meplr"), ("geaoe", "mrlpn")),
    (("toe", "ote"), ("fas", "sfa"), ("ric", "cir"), ("fri", "rif")),
    (("nd", "ss"), ("me", "sh"), ("ce", "ph"), ("rn", "se")),
    (
        ("cof.e.", "co.f.e"),
        ("refil.", "refi.l"),
        ("o.dles", ".odles"),
        ("acros.", "acro.s"),
    ),
    (
        ("Dog-Run", "doG-ruN"),
        ("Key-Pad", "keY-paD"),
        ("Sun-Hat", "suN-haT"),
        ("Bus-Top", "buS-toP"),
    ),
    (
        ("[SR]9624", "9624[SR]"),
        ("[PL]6317", "6317[PL]"),
        ("[WA]2439", "2439[WA]"),
        ("[XB]1503", "1503[XB]"),
    ),
    (
        ("110101", "001010"),
        ("011101", "100010"),
        ("101100", "010011"),
        ("011110", "100001"),
    ),
    (("almur", "uralm"), ("azebl", "zebla"), ("aoper", "raope"), ("alcor", "ralco")),
    (
        ("mteaug", "tmugea"),
        ("fhenox", "hfoxen"),
        ("fmaogp", "mfogap"),
        ("poskty", "spotky"),
    ),
    (
        ("erbmal", "rembla"),
        ("pzhyer", "zpyhre"),
        ("rzquat", "zruqta"),
        ("greldi", "rgleid"),
    ),
    (
        ("by/ma/xz", "ma/by/xz"),
        ("bm/jf/kx", "jf/bm/kx"),
        ("fz/td/wb", "wb/td/fz"),
        ("ep/ic/lb", "lb/ic/ep"),
    ),
)


class JoinOrder(unittest.TestCase):
    def test_manual_answers_and_reversed_order(self):
        for row, expected in zip(factory(), EXPECTED, strict=True):
            name, (left, right), *inputs = row
            with self.subTest(task=name):
                self.assertEqual(tuple((left(*a), right(*a)) for a in inputs), expected)
                self.assertEqual(
                    tuple((right(*a), left(*a)) for a in inputs),
                    tuple((b, a) for a, b in expected),
                )

    def test_width_and_types(self):
        self.assertIsInstance(factory(), tuple)
        self.assertEqual(len(factory()), 16)
        for j, (name, pair, *calls) in enumerate(factory()):
            with self.subTest(task=name):
                self.assertEqual(len(pair), 2)
                self.assertEqual(len(calls), 4)
                self.assertEqual(len({len(repr(x)) for x in calls}), 1)
                outputs = [fn(*x) for x in calls for fn in pair]
                self.assertEqual(len(set(map(repr, outputs))), 8)
                self.assertEqual(len(set(map(type, outputs))), 1)
                self.assertEqual(len({len(repr(v)) for v in outputs}), 1)
                for arg in calls:
                    self.assertIsInstance(arg, tuple)
                    self.assertLessEqual(len(repr(arg)), 28)
                    if j >= 12:
                        for fn in pair:
                            self.assertEqual(Counter("".join(arg)), Counter(fn(*arg)))
                for val in [*outputs, *calls]:
                    text = repr(val)
                    self.assertTrue(text.isascii() and text.isprintable())
                    self.assertLessEqual(
                        len(text), 28 if isinstance(val, tuple) else 18
                    )
                    self.assertEqual(ast.literal_eval(text), val)

    def test_disjoint_panels(self):
        from rtm_repair_memoprobe_order import factory as old_order
        from rtm_repair_memoprobe_other import factory as old_other

        old = (
            first_numeric()
            + first_text()
            + second_numeric()
            + second_text()
            + third_numeric()
            + third_text()
            + fourth_sequence()
            + fourth_control()
            + fifth_order()
            + fifth_other()
            + sixth_order()
            + sixth_other()
            + seventh_order()
            + seventh_other()
            + eighth_order()
            + eighth_other()
            + ninth_order()
            + ninth_other()
            + tenth_order()
            + tenth_other()
            + eleventh_order()
            + eleventh_other()
        )

        prior_inputs = {row[0] for pair in old for row in pair[2:]}
        prior_names = {name for pair in old for name in pair[:2]}
        for names, _, *inputs in old_order() + old_other():
            prior_names.update(names)
            prior_inputs.update(map(repr, inputs))
        names = {row[0] for row in factory()}
        args = [repr(x) for row in factory() for x in row[2:]]
        self.assertEqual(len(names), 16)
        self.assertEqual(len(set(args)), 64)
        self.assertFalse(names.intersection(prior_names))
        self.assertEqual(set(args).intersection(prior_inputs), set())

    def test_feature_distinction(self):
        for name, functions, *calls in factory():
            for x in calls:
                with self.subTest(task=name, args=x):
                    features = [paired(repr(x), repr(f(*x))) for f in functions]
                    for a, b in zip(*features, strict=True):
                        self.assertGreater(np.linalg.norm(a - b), 1e-12)
                        np.testing.assert_allclose(
                            np.linalg.norm([a, b], axis=1), 1, rtol=0, atol=1e-12
                        )
