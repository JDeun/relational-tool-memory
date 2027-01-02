"""Small hand cases for TERN. No study run."""

import unittest
from fractions import Fraction

import rtm_repair_memodaydory_tern as tern


class TernTests(unittest.TestCase):
    def test_exact_compatibility(self):
        self.assertEqual(tern.d_states({("--", None), (None, "++")}), 1)
        pairs = {("--", "-+"), ("--", "++"), ("--", None), (None, "-+")}
        self.assertEqual(tern.d_states(pairs), 2)
        pairs.update({("-+", None), ("++", None), (None, "+-")})
        self.assertEqual(tern.d_states(pairs), 4)

    def test_copy_has_one_possible_reply(self):
        p = tern.policy((1, 1, 1, -1, -1, 1), 1)
        self.assertIsNone(p.answers["D+"])
        self.assertEqual(p.answers["D-"], p.answers["stop"])
        self.assertNotEqual(p.action, "D")

    def test_unselected_stop_is_irrelevant(self):
        answers = dict.fromkeys(("stop", "D-", "D+", "V-", "V+", "K-", "K+"), "--")
        first = tern.Policy((1, 1, 1, 1, 1, 0), Fraction(3, 4), "V", answers)
        second = first._replace(answers=answers | {"stop": "++"})
        rows = [first, second]
        self.assertEqual(tern.minimum(rows, "optimal"), {"states": 1, "bits": 0})
        self.assertEqual(tern.minimum(rows, "all"), {"states": 2, "bits": 1})
        rows.append(first._replace(action="K"))
        self.assertEqual(tern.minimum(rows, "optimal")["states"], 2)

    def test_witness_requires_shared_support(self):
        first = tern.Policy(
            (1, 1, 1, 1, 1, 1),
            Fraction(1, 4),
            "stop",
            {"stop": "--", "D-": None, "K-": "--"},
        )
        other = first._replace(answers=first.answers | {"D-": "++"})
        self.assertIsNone(tern.witness([first, other]))
        changed = other._replace(answers=other.answers | {"K-": "+-"})
        self.assertEqual(tern.witness([first, changed])["response"], "K-")
        self.assertIsNone(
            tern.witness([first, changed._replace(rt_positive=Fraction(3, 4))])
        )
