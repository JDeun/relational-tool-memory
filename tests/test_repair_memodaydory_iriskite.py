import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_iriskite as m


class Hazard(unittest.TestCase):
    def test_switch(self):
        a, b = Q(1, 5), Q(1, 20)
        self.assertEqual(m.conditional(a, b)[:2], [Q(23, 100), Q(73, 92)])
        self.assertEqual(m.conditional(b, a)[:2], [Q(23, 100), Q(7, 23)])

    def test_noise(self):
        first = m.moments(Q(1, 10), Q(1, 20), Q(1, 5))
        second = m.moments(Q(1, 10), Q(79, 320), Q(1, 10))
        self.assertEqual(first[0], second[0])
        self.assertNotEqual(first[1], second[1])
