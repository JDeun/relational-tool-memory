"""Hand-computed reference answers and holdout checks for R7521."""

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
from rtm_repair_memofrozen_order import entries
from rtm_repair_memolearn_numeric import entries as second_numeric
from rtm_repair_memolearn_text import entries as second_text
from rtm_repair_memopos_control import entries as fourth_control
from rtm_repair_memopos_feature import WIDTH, encode
from rtm_repair_memopos_sequence import entries as fourth_sequence

# Manual answers for two histories and a new argument. Offsets start at zero.
EXPECTED = (
    ((0, 3), (4, 1), (2, 5)),
    ((5, 0), (4, 1), (2, 3)),
    (((0, 1), (1, 2)), ((2, 3), (0, 2)), ((3, 4), (0, 3))),
    (((1, 3), (1, 2)), ((2, 2), (0, 2)), ((1, 1), (2, 1))),
    (((3, 5), (1, 7)), ((3, 6), (0, 7)), ((4, 7), (2, 11))),
    (((3, 6), (4, 7)), ((5, 10), (7, 12)), ((7, 14), (10, 17))),
    (((0, 3), (2, 6)), ((3, 6), (0, 4)), ((1, 3), (2, 7))),
    (("bep", "tec"), ("ntl", "gta"), ("pae", "nap")),
    (("ooewdn", "wdnooe"), ("eolmn", "lmneo"), ("eipncl", "pnclei")),
    (("tengirena", "nargenite"), ("ferost", "toserf"), ("paech", "heacp")),
    (("rttsss", "sssttr"), ("errccc", "cccrre"), ("ikzzjjj", "jjjzzik")),
    (("thnduer", "ndherut"), ("whstile", "sthleiw"), ("orgaimi", "garmiio")),
    (
        ("choolceat", "coectoahl"),
        ("pincoesne", "pcseennio"),
        ("glowowsrm", "gwswmorlo"),
    ),
    (
        ("mi/ra/nu/sa", "ra/nu/sa/mi"),
        ("xi/de/po/ma", "de/po/ma/xi"),
        ("zo/un/la/me", "un/la/me/zo"),
    ),
    (("ogd", "gdo"), ("apre", "erpa"), ("lrmua", "raulm")),
    (
        ([2, 6, 3, 8], [6, 2, 8, 3]),
        ([1, 5, 4, 9], [5, 1, 9, 4]),
        ([3, 7, 2, 5], [7, 3, 5, 2]),
    ),
)


class FrozenOrder(unittest.TestCase):
    def test_hand_computed_answers(self):
        for pair, expected in zip(entries(), EXPECTED, strict=True):
            with self.subTest(operations=pair[:2]):
                self.assertEqual(
                    tuple(row[1:] for row in pair[2:]),
                    tuple((repr(a), repr(b)) for a, b in expected),
                )

    def test_holdout(self):
        prior = (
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
        )
        operators = {name for pair in entries() for name in pair[:2]}
        args = {row[0] for pair in entries() for row in pair[2:]}
        self.assertEqual(len(operators), 32)
        self.assertEqual(len(args), 48)
        self.assertTrue(
            operators.isdisjoint(name for pair in prior for name in pair[:2])
        )
        self.assertTrue(args.isdisjoint(row[0] for pair in prior for row in pair[2:]))
        answers = {tuple(row[1:] for row in pair[2:]) for pair in prior}
        for pair in entries():
            self.assertNotIn(tuple(row[1:] for row in pair[2:]), answers)

    def test_panel(self):
        panel = entries()
        self.assertEqual(len(panel), 16)
        self.assertEqual(panel, entries())
        for i, pair in enumerate(panel):
            with self.subTest(operations=pair[:2]):
                self.assertEqual(len(pair), 5)
                self.assertEqual(len({s for row in pair[2:] for s in row[1:]}), 6)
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

    def test_feature_width_and_norm(self):
        runs = np.asarray([pair[2:] for pair in entries()])
        base, augmented = encode(runs)
        self.assertEqual(base.shape, (16, 3, 2, 1426))
        self.assertEqual(augmented.shape, (16, 3, 2, base.shape[-1] + WIDTH))
        for phi in (base, augmented):
            np.testing.assert_allclose(
                np.linalg.norm(phi, axis=-1), 1, rtol=0, atol=1e-12
            )
