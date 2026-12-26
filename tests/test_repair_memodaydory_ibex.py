import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_ibex as i


class ReferenceTests(unittest.TestCase):
    def test_fair_and_perfect_copy(self):
        self.assertEqual(i.law(0, 0), (Q(1, 4),) * 4)
        self.assertEqual(i.law(0, 0, 1), (Q(1, 2), 0, 0, Q(1, 2)))
        self.assertEqual(i.law(1, -1), (1, 0, 0, 0))

    def test_shared_candidate(self):
        r, b, h = Q(1, 2), Q(1, 2), Q(1, 3)
        p = i.law(r, b, h)
        self.assertEqual(i.moments(p), (Q(1, 4), Q(1, 2)))
        self.assertEqual(p, i.enumerate_errors(r, b, h))

    def test_incompatible_and_boundary(self):
        self.assertEqual(i.candidates(Q(0), Q(0)), [])
        self.assertEqual(i.candidates(Q(1, 16), Q(1)), [(Q(1, 4), Q(1, 4), Q(1))])
        with self.assertRaises(ValueError):
            i.law(1, 1, -1)
        with self.assertRaises(ValueError):
            i.moments((0, 0, 1, 0))

    def test_signed_ambiguity(self):
        envs = ((Q(4, 5), Q(1, 5)), (Q(-4, 5), Q(-1, 5)))
        result = i.partition(envs, False)
        self.assertEqual(result["classes"], 1)
        self.assertEqual(result["accuracy"], Q(3, 4))
        self.assertEqual(result["rows"][0]["action"], "fallback")

    def test_ties(self):
        for r in (Q(1, 2), Q(-1, 2)):
            self.assertEqual(i.terminal(r), ("fallback", Q(3, 4)))
        self.assertEqual(i.terminal(Q(-4, 5)), ("reverse", Q(9, 10)))
