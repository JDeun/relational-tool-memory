import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_rhea as a


class TestTraining(unittest.TestCase):
    def test_mass(self):
        self.assertEqual(a.count_mass(Q(2, 3), 1), Q(4, 9))

    def test_not_complemented_twice(self):
        self.assertEqual(a.calibrate(2, 2)[0], Q(9, 625))

    def test_conditional_mixture(self):
        worlds = {(0, "toy"): (Q(1), Q(1), Q(0)), (1, "toy"): (Q(0), Q(0), Q(1))}
        self.assertEqual(a.belief(worlds, (1, 2), 5), (Q(1, 3), 0, 0, Q(2, 3)))

    def test_forced_split(self):
        worlds = {"L": (Q(1), Q(3, 4), Q(1, 8)), "R": (Q(0), Q(1, 4), Q(7, 8))}
        leaves = a.terminal(worlds, ({"choice": "A"}, "a", "b"), (Q(1), 0, 0, Q(1)))
        self.assertEqual(list(leaves), [Q(3, 4), Q(1, 4)])

    def test_wrong_answer(self):
        with self.assertRaises(ArithmeticError):
            list(a.terminal({}, "b", (Q(1), Q(1))))

    def test_ties(self):
        self.assertEqual(list(a.terminal({}, "a", (Q(1), Q(1)))), [Q(1, 2)])
