"""Independent hand checks for the CROSSBILL decision problem."""

import unittest
from fractions import Fraction as F
from itertools import permutations, product

import rtm_repair_memodaydory_crossbill as c


class Crossbill(unittest.TestCase):
    def test_probe_ties_and_inversion(self):
        opposite = (F(1, 2), F(59, 64), F(31, 64), F(31, 64))
        self.assertEqual(c.utility(4, 0, 2, 1), opposite)
        self.assertEqual(c.utility(4, 0, 2, 15), opposite)
        tied = c.utility(4, 2, 1, 6)
        self.assertEqual(tied, (F(1, 2), F(31, 64), F(43, 64), F(43, 64)))
        self.assertEqual(c.best(tied), 2)

    def test_signed_masses_against_explicit_bits(self):
        # Asymmetric prior, A=1 with probability 1/4, B=1 with probability 1/2.
        joint = [[[F(0), F(0)] for _ in range(2)] for _ in range(4)]
        for r, a, b in product((0, 1), repeat=3):
            w = F(3 if r else 5, 8) * F(1 if a else 3, 4) * F(1, 2)
            answer = b if r else a
            for row, bit, err in zip(
                joint, (0, r, a, b), (0, F(10, 16), F(1, 8), F(1, 8)), strict=True
            ):
                row[bit][answer] += w * (1 - err)
                row[1 - bit][answer] += w * err
        expected = tuple(
            sum(map(max, m)) - (F(1, 64) if i else 0) for i, m in enumerate(joint)
        )
        self.assertEqual(c.utility(3, 1, 1, 10), expected)

    def test_clipped_simplex(self):
        uniform = c.law((1, 1, 1))
        self.assertEqual(
            set(c.vertices(uniform, F(1, 4))),
            set(permutations((F(1, 12), F(1, 3), F(7, 12)))),
        )
        p = c.law((6, 1, 1))
        points = c.vertices(p, F(1, 4))
        self.assertIn((1, 0, 0), points)
        self.assertIn((F(5, 8), 0, F(3, 8)), points)
        self.assertEqual(len(points), 5)
        self.assertTrue(all(c.tv(p, x) == F(1, 4) for x in points))

    def test_floor_and_regret_can_disagree(self):
        # First action returns p0 in [1/2, 1], second always returns 5/8.
        # Worst regret compares with the best action for the *law*.
        table = tuple((F(i == 0), F(5, 8), F(1, 2), F(0)) for i in range(3))
        center = c.law((6, 1, 1))
        ev = c.evaluate(table, center, F(1, 4))
        self.assertEqual(ev.choices, (0, 1, 0))
        self.assertEqual(ev.worst[:2], (F(1, 2), F(5, 8)))
        self.assertEqual(ev.regret[:2], (F(1, 8), F(3, 8)))
        self.assertEqual(ev.regret_at[1], (1, 0, 0))
        case = ((4, 0, 1, "low", F(1, 4)), ev)
        summary, examples = c.summarize([case])
        gains = summary["comparisons"]["maximinVsTrain"]
        self.assertEqual(gains["trainNet"]["largestLoss"], F(1, 8))
        self.assertEqual(gains["worstNet"]["largestGain"], F(1, 8))
        self.assertEqual(gains["maxRegret"]["largestLoss"], F(1, 4))
        self.assertEqual(len(examples), 1)

    def test_zero_radius_and_tie_order(self):
        table = ((F(1), F(1), F(0), F(1)),) * 3
        ev = c.evaluate(table, c.law((3, 1, 3)), F(0))
        self.assertEqual(ev.choices, (0, 0, 0))
        self.assertEqual(ev.train, ev.worst)
        self.assertEqual(ev.regret, (0, 0, 1, 0))
