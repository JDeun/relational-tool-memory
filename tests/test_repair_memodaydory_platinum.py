import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_platinum as p


class TestPlatinum(unittest.TestCase):
    def test_empty(self):
        with self.assertRaises(ArithmeticError):
            p.summary([0] * 7, 4, 0)

    def test_keep(self):
        a = [0] * 7
        p.add(a, 1, 1, 15, False, (0, 0, 0, 0), 2)
        x = p.summary(a, 2, Q(1, 32))
        self.assertEqual(x["net"], 0)
        self.assertEqual(x["error"], Q(1, 2))

    def test_trigger(self):
        a = [0] * 7
        p.add(a, 1, 2, 14, True, (0, 1, 2, 0), 2)
        x = p.summary(a, 2, Q(1, 32))
        self.assertEqual(x["fix"], Q(7, 16))
        self.assertEqual(x["lose"], Q(1, 16))
        self.assertEqual(x["net"], Q(11, 32))
        self.assertEqual(x["error"], 0)

    def test_same(self):
        a = [0] * 7
        p.add(a, 1, 2, 14, False, (1, 1, 2, 2), 2)
        x = p.summary(a, 2, Q(1, 32))
        self.assertEqual(x["changed"], 0)
        self.assertEqual(x["read"], 1)
        self.assertEqual(x["net"], Q(-1, 8))

    def test_mix(self):
        self.assertEqual(p.average({"a": Q(1, 4)}, {"a": Q(1, 2)}), {"a": Q(3, 8)})

    def test_freeze(self):
        self.assertEqual(p.tuples([["F", 0, 1], 1]), (("F", 0, 1), 1))
