"""Small exact checks for fresh-probe decision timing."""

import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_antimony as a


class TimingTests(unittest.TestCase):
    def test_starting_point(self):
        point = (F(1), F(0), F(0), F(0))
        self.assertEqual(a.transition(point), (F(21, 32), F(7, 32), F(3, 32), F(1, 32)))
        self.assertEqual(a.transition(point, F(1), F(1)), tuple(reversed(point)))

    def test_uniform_world_ties(self):
        for goal in ("hit", "joint"):
            selected, score = a.decode((F(1, 8),) * 8, goal)
            self.assertEqual(selected, (1, 1, 1, 1))
            self.assertEqual(score, a.Score(F(1), F(1, 2), F(1, 8), F(0)))

    def test_incoherent_majority(self):
        mass = tuple(
            F(1, 3) if w == 1 and (x, y) != (1, 1) else F(0) for x, y, w in a.r.TRUTH
        )
        selected, score = a.decode(mass, "hit")
        self.assertEqual(selected, (-1, -1, -1, 1))
        self.assertEqual((score.hit, score.joint, score.invalid), (F(3, 4), 0, 1))
        selected, score = a.decode(mass, "joint")
        self.assertEqual(selected, (1, -1, -1, 1))
        self.assertEqual((score.joint, score.invalid), (F(1, 3), 0))

    def test_known_pair_stops(self):
        point = (F(1, 2), F(0), F(0), F(0))
        case = (0, 1, -1)
        score, code = a.optimize(point, case, "hit", 1)
        self.assertEqual(code, ".")
        self.assertEqual(score.calls, 0)
        self.assertEqual(score.mass, sum(a.r.expand(point, *case)))

    def test_call_cost_is_branch_weighted(self):
        left = a.Score(F(1, 4), F(1, 4), F(1, 4), F(0), C=F(1, 4))
        right = a.Score(F(3, 4), F(3, 4), F(3, 4), F(0))
        total = a.branch("N", (left, right))
        self.assertEqual(total.calls, F(5, 4))
        self.assertEqual(total.net("joint"), 1 - F(5, 512))

    def test_fixed_tie_priority(self):
        self.assertEqual(
            a.FIXED, ("", "N", "NN", "NP", "NC", "P", "PP", "PC", "C", "CC")
        )
