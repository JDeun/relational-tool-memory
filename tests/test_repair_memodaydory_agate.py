import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_agate as a


class TestAgate(unittest.TestCase):
    def test_one(self):
        self.assertEqual(a.joint((1,), Q(1, 2), Q(1, 8)), (Q(1, 16), Q(7, 16)))

    def test_copy(self):
        self.assertEqual(a.joint((0, 1), Q(1), Q(1, 4)), (0, 0))

    def test_external(self):
        self.assertEqual(a.joint((0, 1), Q(1), Q(1, 4), True), (Q(3, 32), Q(3, 32)))

    def test_random_sign(self):
        self.assertEqual(a.recover(Q(1, 3), Q(1, 3))["e"], Q(1, 2))

    def test_singular(self):
        self.assertFalse(a.recover(Q(1), Q(1))["identified"])

    def test_orientation(self):
        fit = a.recover(Q(1, 4), Q(1, 16))
        self.assertEqual(
            (fit["rho"], fit["e"], fit["reverse_e"]), (0, Q(1, 4), Q(3, 4))
        )

    def test_infeasible(self):
        with self.assertRaises(ValueError):
            a.recover(Q(1, 2), Q(1, 8))
