import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_steel as s


class Steel(unittest.TestCase):
    def test_keep(self):
        m = s.summary([32, 0, 0, 0, 0, 0], 2)
        self.assertEqual(m["hit"], Q(39, 64))
        self.assertEqual(m["net"], 0)

    def test_perfect_relation(self):
        x = s.gains(1, 1, 1, 1, (0, 1, 0, 0), False)
        self.assertEqual(x, (16, 0, 32, 0, 0))

    def test_wrong_sign(self):
        x = s.gains(1, 1, -1, 1, (0, 1, 0, 0), False)
        self.assertEqual(x, (0, 16, 32, 0, 0))

    def test_unrelated_fixed(self):
        x = s.gains(1, -1, 1, 6, (1, 0, 0, 0), False)
        self.assertEqual(x, (2, 14, 32, 0, 0))

    def test_flip(self):
        x = s.gains(1, -1, 1, 6, (1, 1, 2, 0), True)
        self.assertEqual(x, (20, 44, 64, 64, 0))
        m = s.summary([32, *x], 2)
        self.assertEqual(m["net"], -Q(3, 8) - s.PRICE)

    def test_mixed_exposures(self):
        law = s.t.Law(copy=1)
        tree = s.tuples([["F", 1, 1]] * 8)
        d = law.scale
        self.assertEqual(s.exposures(law, tree), (d // 2, d // 2, 0, d))

    def test_orientation(self):
        self.assertEqual(
            s.gains(3, 1, -1, 1, (2, 2, 1, 1), False),
            s.gains(3, -1, 1, 1, (2, 2, 1, 1), False),
        )
