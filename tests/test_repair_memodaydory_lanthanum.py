import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_lanthanum as l


class Lanthanum(unittest.TestCase):
    def test_reference(self):
        self.assertEqual(l.reference(2, 1), Q(13, 16) ** 2)
        self.assertEqual(l.reference(-1, 1), 2 * Q(13, 16) * Q(3, 16) ** 2)

    def test_vote(self):
        self.assertEqual(l.vote(-4, -1, Q(4, 5)), Q(11, 16) ** 4)
        self.assertEqual(l.vote(4, 1, Q(7, 10)), Q(5, 8) ** 4)

    def test_factor(self):
        self.assertEqual(l.factor((0, -2, -1)), (-1, 1, -1, -1))

    def test_ties(self):
        choices, bad = l.options((0, 0, 1), [Q(1, 8)] * 8)
        self.assertFalse(bad)
        self.assertEqual(set(choices.values()), {(1, 1, 1, 1)})

    def test_disjoint(self):
        # Three equally likely, distinct assignments. Their three marginal
        # choices are inconsistent, while each world is a joint optimum.
        mass = [Q(1, 3) if i in (1, 3, 5) else Q() for i in range(8)]
        choices, bad = l.options((0, 0, 1), mass)
        self.assertTrue(bad)
        self.assertEqual(choices["marginal"], (-1, -1, -1, 1))
        self.assertEqual(choices["joint"], (1, -1, -1, 1))

    def test_lexical_disagreement(self):
        # A second coordinate tie changes the preferred answer but still
        # admits a co-optimal consistent assignment.
        mass = [Q(1, 2) if i in (1, 3) else Q() for i in range(8)]
        choices, bad = l.options((0, 0, 1), mass)
        self.assertNotEqual(choices["joint"], choices["marginal"])
        self.assertFalse(bad)
