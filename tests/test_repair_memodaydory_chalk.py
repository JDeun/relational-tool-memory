"""CHALK hand checks on single atoms and two-outcome decisions."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_chalk as c


class TestChalk(unittest.TestCase):
    def test_unflipped_atom(self):
        self.assertEqual(c.joint(0, (1, 1, 0), 1), Q(7 * 3 * 31, 2 * 8 * 4 * 32))

    def test_complement_atom(self):
        self.assertEqual(c.joint(1, (1, 1, 0), 0), c.joint(0, (1, 1, 0), 1))
        self.assertEqual(c.joint(1, (1, 1, 0), 1), Q(1, 2 * 8 * 4 * 32))

    def test_mask_order(self):
        pairs = [(Q(1, 8), Q(3, 8)), (Q(1, 2), Q(0))]
        self.assertEqual(c.risk(pairs, 1), Q(1, 8))
        self.assertEqual(c.risk(pairs, 2), Q(7, 8))
        self.assertEqual(c.best(pairs), {"mask": 1, "error": Q(1, 8)})

    def test_tie(self):
        self.assertEqual(c.best([(Q(1, 2), Q(1, 2))])["mask"], 0)

    def test_control_forced_need(self):
        self.assertEqual(c.likelihood(1, (1,)), Q(1, 8))
        self.assertEqual(c.likelihood(0, (1,)), Q(7, 8))

    def test_independent_repeats(self):
        self.assertEqual(c.likelihood(0, (1, 1, 0)), Q(49, 512))
        self.assertEqual(c.likelihood(1, (1, 1, 0)), Q(7, 512))
