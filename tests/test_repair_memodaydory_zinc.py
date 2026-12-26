import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_zinc as z


class TestZinc(unittest.TestCase):
    def test_no_orientation(self):
        masses = z.initial((0, 0, 1))
        self.assertEqual(masses[0], Q(7 * 3 * 31, 8 * 8 * 4 * 32))
        self.assertEqual(sum(masses[:4]), sum(masses[4:]))

    def test_copy_zero(self):
        x = tuple(Q(s == (1, 0, 1)) for s in z.STATES)
        self.assertEqual([sum(m) for m, _ in z.outcomes(x, 0, "R")], [1, 0])
        self.assertEqual(
            [(sum(m), v) for m, v in z.outcomes(x, 0, "F")],
            [(Q(1, 8), 0), (Q(7, 8), 0)],
        )

    def test_keep_tie(self):
        self.assertEqual(z.solve(Q(1), Q(1), Q(1), 0), (0, (0,) * 8))

    def test_flip(self):
        score = z.replay((1,) * 8, Q(3, 4), Q(1, 4), Q(1))
        self.assertEqual(score["net"], Q(1, 4))
        self.assertEqual(score["hit"], Q(5, 8))
        self.assertEqual(score["fix"], Q(5, 8))
        self.assertEqual(score["lose"], Q(3, 8))
        self.assertEqual(score["error"], Q(1, 2))

    def test_fixed_requests(self):
        tree = ("R", (("F", (0, 0)), ("R", (0, 0))))
        score = z.replay((tree,) * 8, Q(0), Q(0), Q(1, 8))
        self.assertEqual(score["R"], Q(3, 2))
        self.assertEqual(score["F"], Q(1, 2))
        self.assertEqual(score["net"], Q(-3, 8))

    def test_one_check(self):
        value, trees = z.solve(Q(1), Q(1), Q(0), 1)
        self.assertEqual(value, Q(1, 2) - Q(19, 128))
        self.assertTrue(all(t[0] == "R" for t in trees))
