"""Manual R7536 references, prior-panel separation and encoder checks."""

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
from rtm_repair_memofeedback_order import build, entries
from rtm_repair_memofrozen_order import entries as sixth_order
from rtm_repair_memofrozen_other import entries as sixth_other
from rtm_repair_memolearn_numeric import entries as second_numeric
from rtm_repair_memolearn_text import entries as second_text
from rtm_repair_memopos_control import entries as fourth_control
from rtm_repair_memopos_feature import WIDTH, encode
from rtm_repair_memopos_sequence import entries as fourth_sequence

# Values worked out separately for past, check and new request, in that order.
EXPECTED = (
    ((0, 4), (5, 1), (2, 3)),
    (((4, 5), (0, 3)), ((1, 2), (2, 5)), ((0, 1), (1, 4))),
    (("g3", "b6"), ("c7", "f2"), ("e1", "d8")),
    ((3, 6), (9, 2), (5, 7)),
    ((0, 2), (5, 4), (1, 3)),
    (("pio", "ptc"), ("roc", "rhr"), ("jun", "jer")),
    (("sngt", "ulih"), ("eeat", "lphn"), ("muan", "onti")),
    (([1, 4], [2, 3]), ([1, 2], [3, 4]), ([2, 4], [1, 3])),
    (("bear", "baer"), ("uent", "tuen"), ("ecoh", "cohe")),
    (
        ([2, 5, 1, 8], [1, 8, 2, 5]),
        ([4, 6, 2, 9], [2, 4, 9, 6]),
        ([1, 3, 5, 7], [1, 7, 3, 5]),
    ),
    (
        ("a-bcd-efg", "abc-def-g"),
        ("f-ire-st-one", "fir-est-on-e"),
        ("cu-sto-mize", "cust-omi-ze"),
    ),
    (
        ("bokosehlf", "bkoesolhf"),
        ("adevnutre", "aedunvrte"),
        ("snwofalke", "swnafokle"),
    ),
    (("ietrg", "rgtie"), ("iasllc", "saicll"), ("ieplx", "lxpie")),
    (
        ([1, 7, 5, 8], [8, 7, 1, 5]),
        ([2, 4, 3, 9], [9, 4, 3, 2]),
        ([1, 2, 5, 7, 6], [7, 6, 5, 1, 2]),
    ),
    (("aabbcc", "bbaacc"), ("rreeedd", "ddrreee"), ("ttaarn", "rttaan")),
    (("bhsiop", "pishob"), ("brzeee", "ereezb"), ("maogirld", "dlrigoam")),
)


class FeedbackOrder(unittest.TestCase):
    def test_manual_and_callback(self):
        def opposite(names, functions, past, probe, query):
            return tuple(
                (functions[1](*args), functions[0](*args))
                for args in (past, probe, query)
            )

        for pair, reverse, expected in zip(
            entries(), build(opposite), EXPECTED, strict=True
        ):
            with self.subTest(ops=pair[:2]):
                self.assertEqual(
                    tuple(row[1:] for row in pair[2:]),
                    tuple((repr(a), repr(b)) for a, b in expected),
                )
                self.assertEqual(reverse, tuple((b, a) for a, b in expected))

    def test_holdout(self):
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
        )
        names = {name for pair in entries() for name in pair[:2]}
        args = {row[0] for pair in entries() for row in pair[2:]}
        self.assertEqual(len(names), 32)
        self.assertEqual(len(args), 48)
        self.assertTrue(names.isdisjoint(name for pair in old for name in pair[:2]))
        self.assertTrue(args.isdisjoint(row[0] for pair in old for row in pair[2:]))
        outcomes = {tuple(row[1:] for row in pair[2:]) for pair in old}
        for pair in entries():
            self.assertTrue(
                tuple(row[1:] for row in pair[2:]) not in outcomes, pair[:2]
            )
            self.assertTrue(
                tuple(row[:0:-1] for row in pair[2:]) not in outcomes, pair[:2]
            )

    def test_no_padding_or_length_advantage(self):
        panel = entries()
        self.assertEqual(panel, entries())
        self.assertEqual(len(panel), 16)
        for i, pair in enumerate(panel):
            with self.subTest(operations=pair[:2]):
                self.assertEqual(len(pair), 5)
                self.assertEqual(len({s for row in pair[2:] for s in row[1:]}), 6)
                for x, a, b in pair[2:]:
                    args = ast.literal_eval(x)
                    self.assertIsInstance(args, tuple)
                    self.assertIs(type(ast.literal_eval(a)), type(ast.literal_eval(b)))
                    self.assertEqual(len(a), len(b))
                    for text, width in ((x, 28), (a, 18), (b, 18)):
                        self.assertTrue(text.isascii() and text.isprintable())
                        self.assertLessEqual(len(text), width)
                        self.assertEqual(repr(ast.literal_eval(text)), text)
                    if i >= 8:
                        self.assertEqual(Counter(a), Counter(b))
                        self.assertEqual(Counter(a), Counter(repr(args[0])))

    def test_feature_width_and_norm(self):
        base, augmented = encode(np.array([pair[2:] for pair in entries()]))
        self.assertEqual(base.shape, (16, 3, 2, 1426))
        self.assertEqual(augmented.shape, (16, 3, 2, 1426 + WIDTH))
        for phi in (base, augmented):
            np.testing.assert_allclose(
                np.linalg.norm(phi, axis=-1), 1, rtol=0, atol=1e-12
            )
