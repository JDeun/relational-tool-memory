"""R7611. Manual results, independent operation order and feature checks."""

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
from rtm_repair_memolearn_numeric import entries as second_numeric
from rtm_repair_memolearn_text import entries as second_text
from rtm_repair_memopos_control import entries as fourth_control
from rtm_repair_memopos_feature import WIDTH, encode
from rtm_repair_memopos_sequence import entries as fourth_sequence
from rtm_repair_memoprobe_order import factory
from rtm_repair_memorepeat_policy import history
from rtm_repair_memoselect_order import entries as ninth_order
from rtm_repair_memoselect_other import entries as ninth_other
from rtm_repair_memosigned_order import entries as tenth_order
from rtm_repair_memosigned_other import entries as tenth_other

# Each row lists the two hand-derived labels for past, repeat and query.
EXPECTED = (
    (("xz", "yz"), ("ae", "be"), ("lh", "dh")),
    (("xz", "yz"), ("ce", "de"), ("ms", "as")),
    (("yz", "xz"), ("ce", "de"), ("df", "if")),
    (("yz", "xz"), ("ae", "be"), ("he", "ee")),
    (("a", "c"), ("e", "g"), ("k", "z")),
    (("b", "d"), ("f", "h"), ("p", "w")),
    (("c", "a"), ("e", "h"), ("v", "u")),
    (("d", "b"), ("f", "g"), ("x", "r")),
    (("ccaabb", "aabbcc"), ("ddaabb", "aabbdd"), ("cddaab", "aabddc")),
    (("ccaabb", "aabbcc"), ("aaddbb", "ddaabb"), ("ccadbb", "dabbcc")),
    (("ccaabb", "aaccbb"), ("aabbdd", "ddaabb"), ("ccaabd", "daaccb")),
    (("aaccbb", "aabbcc"), ("aabbdd", "aaddbb"), ("acbbdd", "addbbc")),
    (("debcaa", "edcbaa"), ("jjhifg", "jjihgf"), ("etanpl", "tenalp")),
    (("decbaa", "edbcaa"), ("jjihgf", "jjhifg"), ("leddas", "elddsa")),
    (("decbaa", "edbcaa"), ("jjihfg", "jjhigf"), ("kycibr", "ykicrb")),
    (("debcaa", "edcbaa"), ("jjhigf", "jjihfg"), ("etblog", "telbgo")),
)


def rendered():
    return tuple(
        (
            *names,
            *((repr(args), repr(left(*args)), repr(right(*args))) for args in calls),
        )
        for names, (left, right), *calls in factory()
    )


class ProbeOrder(unittest.TestCase):
    def test_manual_and_history(self):
        for pair, spec, expected in zip(rendered(), factory(), EXPECTED, strict=True):
            _, functions, past, probe, query = spec
            left, right = functions
            with self.subTest(ops=pair[:2]):
                self.assertEqual(
                    tuple(row[1:] for row in pair[2:]),
                    tuple((repr(a), repr(b)) for a, b in expected),
                )
                self.assertEqual(
                    tuple((right(*x), left(*x)) for x in (past, probe, query)),
                    tuple((b, a) for a, b in expected),
                )
                self.assertEqual(history(functions, past, probe), pair[2:4])

    def test_ambiguity_with_one_record(self):
        panel = factory()
        self.assertIsInstance(panel, tuple)
        self.assertEqual(len(panel), 16)
        for start in range(0, len(panel), 4):
            group = panel[start : start + 4]
            past, probe = group[0][2:4]
            self.assertNotEqual(past, probe)
            self.assertTrue(all(row[2:4] == (past, probe) for row in group))
            all_args = (past, probe, *(row[4] for row in group))
            self.assertEqual(len({repr(x) for x in all_args}), 6)
            self.assertEqual(len({tuple(map(type, x)) for x in all_args}), 1)
            self.assertEqual(len({len(repr(x)) for x in all_args}), 1)
            funcs = [f for _, pair, *_ in group for f in pair]
            signatures = [(f(*past), f(*probe)) for f in funcs]
            self.assertEqual(len(set(signatures)), 8)
            for column in zip(*signatures, strict=True):
                counts = Counter(column)
                self.assertLessEqual(len(counts), 4)
                self.assertTrue(all(2 <= n <= 4 for n in counts.values()))
            seen = {value for sig in signatures for value in sig}
            fresh = [f(*q) for _, pair, _, _, q in group for f in pair]
            self.assertEqual(len(set(fresh)), 8)
            self.assertTrue(seen.isdisjoint(fresh))
            answers = [f(*x) for f in funcs for x in all_args]
            self.assertEqual(len({type(y) for y in answers}), 1)
            self.assertEqual(len({len(repr(y)) for y in answers}), 1)

    def test_widths(self):
        for pair in rendered():
            self.assertEqual(len({v for row in pair[2:] for v in row[1:]}), 6)
            for x, a, b in pair[2:]:
                self.assertIsInstance(ast.literal_eval(x), tuple)
                self.assertNotEqual(a, b)
                for text, limit in ((x, 28), (a, 18), (b, 18)):
                    self.assertTrue(text.isascii() and text.isprintable())
                    self.assertLessEqual(len(text), limit)
                    self.assertEqual(repr(ast.literal_eval(text)), text)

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
            + eleventh_order()
            + eleventh_other()
        )
        names = {name for pair in rendered() for name in pair[:2]}
        args = {row[0] for pair in rendered() for row in pair[2:]}
        self.assertEqual(len(names), 32)
        self.assertEqual(len(args), 24)
        self.assertTrue(names.isdisjoint(name for pair in old for name in pair[:2]))
        self.assertTrue(args.isdisjoint(row[0] for pair in old for row in pair[2:]))
        outcomes = {frozenset(v for row in pair[2:] for v in row[1:]) for pair in old}
        for pair in rendered():
            # Ignore both the two candidate labels and all three call positions.
            bundle = frozenset(v for row in pair[2:] for v in row[1:])
            self.assertTrue(bundle not in outcomes, pair[:2])
            outcomes.add(bundle)

    def test_feature_geometry(self):
        base, pos = encode(np.array([pair[2:] for pair in rendered()]))
        self.assertEqual(base.shape, (16, 3, 2, 1426))
        self.assertEqual(pos.shape, (16, 3, 2, 1426 + WIDTH))
        for phi in (base, pos):
            self.assertTrue(
                (np.linalg.norm(phi[:, :, 0] - phi[:, :, 1], axis=-1) > 1e-12).all()
            )
            np.testing.assert_allclose(
                np.linalg.norm(phi, axis=-1), 1, atol=1e-12, rtol=0
            )
