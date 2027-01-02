"""Hand checks for delayed correction and shared-receipt sensitivity."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_mousebird as m


class TestMousebird(unittest.TestCase):
    def setUp(self):
        self.weights = tuple(int(z == (r, 0, -r)) for r, z in m.g.STATES)
        self.one = m.Policy(0, (m.STOP, m.STOP))

    def test_first_readout_is_clean_when_stopping(self):
        best, tree = m.solve((self.weights,), 1, Q(1, 2))
        self.assertEqual(tree, self.one)
        self.assertEqual(best / 2, Q(25, 32) - Q(1, 64))
        self.assertEqual(m.follow(self.weights, tree, Q(1, 2)), (Q(25, 16), 2))

    def test_hidden_cases(self):
        good, bad = m.split(self.weights, 0, 1, Q(1, 4))
        self.assertEqual((sum(good), sum(bad)), (96, 32))
        self.assertEqual(m.g.decide(good)[0], 1)
        self.assertEqual(m.g.decide(bad)[0], -1)

    def test_shared_second_required(self):
        tree = m.Policy(2, (self.one, m.STOP))
        self.assertEqual(m.sensitivity(self.weights, tree), (2, 0, 0))
        a = m.Policy(1, (self.one, m.STOP))
        b = m.Policy(1, (self.one, self.one))
        tree = m.Policy(2, (a, b))
        self.assertEqual(m.sensitivity(self.weights, tree), (0, 1, 2))

    def test_fixed_correction(self):
        schedule = m.Policy(2, (self.one, self.one))
        clean = m.follow(self.weights, schedule, Q(0))
        self.assertEqual(clean, m.follow(self.weights, schedule, Q(1, 4)))
        self.assertEqual(clean[1], 4)
        self.assertEqual(m.sensitivity(self.weights, schedule), (0, 0, 2))
