import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_sapphire as s


class Sapphire(unittest.TestCase):
    def test_single_pair(self):
        self.assertEqual(s.minus(1, 1), Q(7, 32))
        self.assertEqual(s.minus(0, 1), Q(25, 32))
        self.assertEqual(s.minus(Q(1, 8), 1), Q(91, 128))

    def test_empty(self):
        x = s.audit(Q(1, 8), 0)
        self.assertIsInstance(x["minus"], Q)
        self.assertEqual(x["wrong"], 1)
        self.assertEqual((x["calls"], x["changed"], x["corrected_minus"]), (0, 0, 0))

    def test_tie(self):
        self.assertEqual(s.minus(Q(1, 2), 2), Q(1, 4))
        self.assertEqual(s.wrong(Q(1, 2), Q(1, 2)), 0)

    def test_pivotal(self):
        x = s.audit(Q(1, 2), 3)
        self.assertEqual(x["minus_to_plus"], Q(1, 4))
        self.assertEqual(x["plus_to_minus"], Q(1, 4))
        self.assertEqual(x["cost"], Q(3, 512))

    def test_asymmetric_edit(self):
        x = s.audit(1, 1)
        self.assertEqual(x["changed"], 1)
        self.assertEqual(x["corrected_wrong"], Q(25, 32))
        self.assertTrue(x["undo_restored"] and x["redo_restored"])

    def test_majority(self):
        self.assertEqual(s.minus(1, 3), Q(7**3 + 3 * 25 * 7**2, 32**3))
        self.assertEqual(s.minus(1, 3) + s.minus(0, 3), 1)
