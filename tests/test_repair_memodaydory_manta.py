import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_manta as m


class Repair(unittest.TestCase):
    def test_swap(self):
        self.assertEqual(m.opposite("B"), "A")
        with self.assertRaises(ValueError):
            m.opposite("bad")

    def test_bad_log(self):
        with self.assertRaises(ValueError):
            m.normalize({("A", 1): Q()})

    def test_known(self):
        self.assertEqual(m.emission("B", -1, "B", 1), 0)
        self.assertEqual(m.emission("A", -1, "B", 1), Q(3, 4))

    def test_intervention(self):
        joint = {("B", -1): Q(1)}
        self.assertEqual(list(m.possible(joint, "fresh_B")), [((-1,), Q(1), joint)])
        self.assertEqual(list(m.possible(joint, "force_B")), [((1,), Q(1), joint)])

    def test_abstain(self):
        joint = {("A", 1): Q(3, 4), ("A", -1): Q(1, 4)}
        self.assertEqual(m.decide(joint), 0)
        self.assertEqual(m.decide(joint, False), 1)

    def test_payment(self):
        joint = {("A", 1): Q(1)}
        self.assertEqual(m.assess(joint, "force_AB")["net"], "15/16")
        self.assertEqual(m.assess(joint, "none")["net"], "1")

    def test_unseen(self):
        joint = {("B", -1): Q(1)}
        probe = m.support(joint, "B", -1)
        self.assertIsNone(probe["historical_answer"])
        self.assertEqual(probe["old_differs_from_fresh"], "3/8")
