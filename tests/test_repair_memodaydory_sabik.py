import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_sabik as s


class SabikTests(unittest.TestCase):
    def test_zero_budget(self):
        self.assertEqual(s.bins("T_D", 0), [(1, 1)])

    def test_shared_nominal_control(self):
        self.assertEqual(s.bins("S_U", 1), [(4, 4), (46, 46)])

    def test_force_positive(self):
        self.assertEqual(s.bins("T_U", 1), [(1, 4), (49, 46)])

    def test_force_negative_twice(self):
        self.assertEqual(s.bins("T_D", 2), [(169, 100), (962, 800), (1369, 1600)])

    def test_strict_recovery(self):
        self.assertEqual(s.first_use(1, Q(1, 256)), 3)
        self.assertEqual(s.first_use(4, Q(1, 80)), 3)
        self.assertIsNone(s.first_use(1, Q(0)))

    def test_epistemic_mixture(self):
        class Stub:
            def raw(self, q):
                return (
                    (0, 0, 0, 128, 0, 0, 0, 0)
                    if q >= Q(1, 2)
                    else (0, 0, 0, 0, 0, 0, 0, 128)
                )

        pairs = [((3, 1), (0, 4))]
        self.assertEqual(s.payoff(Stub(), pairs, 1, 1), (5, 640))
        self.assertEqual(s.payoff(Stub(), pairs, 3, 1), (9, 1152))
