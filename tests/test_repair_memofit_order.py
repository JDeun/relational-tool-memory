"""R7596. Manual results, independent operation order and feature checks."""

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
from rtm_repair_memofit_order import build, entries
from rtm_repair_memofrozen_order import entries as sixth_order
from rtm_repair_memofrozen_other import entries as sixth_other
from rtm_repair_memolearn_numeric import entries as second_numeric
from rtm_repair_memolearn_text import entries as second_text
from rtm_repair_memopos_control import entries as fourth_control
from rtm_repair_memopos_feature import WIDTH, encode
from rtm_repair_memopos_sequence import entries as fourth_sequence
from rtm_repair_memorepeat_policy import history
from rtm_repair_memoselect_order import entries as ninth_order
from rtm_repair_memoselect_other import entries as ninth_other
from rtm_repair_memosigned_order import entries as tenth_order
from rtm_repair_memosigned_other import entries as tenth_other

# Independently derived answers. All returned offsets are zero based.
EXPECTED = (
    ((0, 2), (1, 5), (8, 4)),
    ((0, 2), (1, 5), (3, 6)),
    (("bgje", "ckia"), ("wbez", "xfdv"), ("eaep", "pein")),
    ((1, 4), (3, 0), (5, 8)),
    (("ro", "ec"), ("as", "wi"), ("er", "ad")),
    ((0, 1), (3, 6), (2, 7)),
    (("sey", "aes"), ("iuk", "euo"), ("fem", "xee")),
    (("ncr", "rcn"), ("qut", "tuq"), ("gra", "arg")),
    (("bkar", "bakr"), ("mits", "itsm"), ("dumr", "drmu")),
    (("CDAB", "BADC"), ("YWZX", "XZYW"), ("NMLK", "LNKM")),
    (
        ([42, 33, 51, 27], [51, 42, 33, 27]),
        ([23, 41, 35, 72], [41, 23, 72, 35]),
        ([25, 44, 81, 37], [81, 25, 44, 37]),
    ),
    (("aebrk", "barek"), ("ldcou", "lcodu"), ("enspi", "spnei")),
    (("tnyrpa", "ryaptn"), ("drnebu", "enubdr"), ("tsnopi", "onipts")),
    (("abccba", "cbaabc"), ("lxyyxl", "yxllxy"), ("stuuts", "utsstu")),
    (("tehet", "etteh"), ("boybb", "bbboy"), ("lekse", "eleks")),
    (
        ([52, 5, 72, 7], [7, 72, 5, 52]),
        ([3, 39, 84, 8], [8, 84, 39, 3]),
        ([21, 2, 6, 69], [69, 6, 2, 21]),
    ),
)


class FitOrder(unittest.TestCase):
    def test_manual_answers_and_reversed_call_order(self):
        def swapped(names, functions, past, probe, query):
            a, b = functions
            return tuple((b(*args), a(*args)) for args in (past, probe, query))

        for pair, reversed_, expected in zip(
            entries(), build(swapped), EXPECTED, strict=True
        ):
            with self.subTest(ops=pair[:2]):
                self.assertEqual(
                    tuple(row[1:] for row in pair[2:]),
                    tuple((repr(a), repr(b)) for a, b in expected),
                )
                self.assertEqual(reversed_, tuple((b, a) for a, b in expected))

    def test_history_only(self):
        def rerun(names, functions, past, probe, query):
            return history(functions, past, probe)

        self.assertEqual(build(rerun), tuple(p[2:4] for p in entries()))

    def test_disjoint_panels(self):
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
        )
        names = {name for pair in entries() for name in pair[:2]}
        args = {row[0] for pair in entries() for row in pair[2:]}
        self.assertEqual(len(names), 32)
        self.assertEqual(len(args), 48)
        self.assertTrue(names.isdisjoint(name for pair in old for name in pair[:2]))
        self.assertTrue(args.isdisjoint(row[0] for pair in old for row in pair[2:]))
        outcomes = {frozenset(v for row in pair[2:] for v in row[1:]) for pair in old}
        for pair in entries():
            # Ignore both the two candidate labels and all three call positions.
            bundle = frozenset(v for row in pair[2:] for v in row[1:])
            self.assertTrue(bundle not in outcomes, pair[:2])
            outcomes.add(bundle)

    def test_matched_widths(self):
        panel = entries()
        self.assertEqual(panel, entries())
        self.assertEqual(len(panel), 16)
        for i, pair in enumerate(panel):
            with self.subTest(ops=pair[:2]):
                self.assertEqual(len(pair), 5)
                self.assertEqual(len({v for row in pair[2:] for v in row[1:]}), 6)
                self.assertEqual(len({len(row[0]) for row in pair[2:]}), 1)
                self.assertEqual(len({len(v) for row in pair[2:] for v in row[1:]}), 1)
                for x, a, b in pair[2:]:
                    args = ast.literal_eval(x)
                    self.assertIsInstance(args, tuple)
                    self.assertIs(type(ast.literal_eval(a)), type(ast.literal_eval(b)))
                    for text, width in ((x, 28), (a, 18), (b, 18)):
                        self.assertTrue(text.isascii() and text.isprintable())
                        self.assertLessEqual(len(text), width)
                        self.assertEqual(repr(ast.literal_eval(text)), text)
                    if i >= 8:
                        self.assertEqual(Counter(a), Counter(b))
                        self.assertEqual(Counter(a), Counter(repr(args[0])))

    def test_feature_geometry(self):
        base, pos = encode(np.array([pair[2:] for pair in entries()]))
        self.assertEqual(base.shape, (16, 3, 2, 1426))
        self.assertEqual(pos.shape, (16, 3, 2, 1426 + WIDTH))
        for phi in (base, pos):
            self.assertTrue(
                (np.linalg.norm(phi[:, :, 0] - phi[:, :, 1], axis=-1) > 1e-12).all()
            )
            np.testing.assert_allclose(
                np.linalg.norm(phi, axis=-1), 1, atol=1e-12, rtol=0
            )
