"""Hand checks on one and two events, without the eight-event study."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_kochab as k


def prob(table, w):
    return Q(sum(table[w]), sum(map(sum, table)))


class EventReadTest(unittest.TestCase):
    def test_current(self):
        law = k._law(1, None, False)
        for env, up in (("P", 49), ("R", 46)):
            table = law[env]["now"]
            self.assertEqual(Q(table[1][0], sum(table[1])), Q(up, 86))
            self.assertEqual(prob(table, 1), Q(43, 50))
            self.assertEqual(*law[env]["next"][1])

    def test_same_event(self):
        law = k._law(1, 0, False)
        self.assertEqual(prob(law["P"]["now"], 3), Q(49**2 + 37**2, 5000))
        self.assertEqual(prob(law["R"]["now"], 3), Q(46**2 + 40**2, 5000))

    def test_fresh(self):
        law = k._law(1, 0, True)
        for env in k.WORLDS:
            self.assertEqual(prob(law[env]["now"], 1), Q(4 * 46 + 10 * 40, 5000))

    def test_bit_order(self):
        # Two successive nominal signs are marginally independent.
        law = k._law(2, 0, False)
        table = law["P"]["now"]
        self.assertEqual(prob(table, 0b101), Q(49**2 + 37**2, 5000) * Q(7, 50))
        self.assertEqual(Q(table[5][0], sum(table[5])), Q(1, 14))

    def test_blind_choice(self):
        options = [[(2, 3, 1), (1, 2, 3)], [(2, 1, 2), (4, 1, 2)]]
        rates = k._adaptive(options, 0, 8)
        self.assertEqual(rates["positions"], [1, 1])
        self.assertEqual(rates["explanation"], Q(3, 4))
        self.assertEqual(rates["now"], Q(1, 2))
