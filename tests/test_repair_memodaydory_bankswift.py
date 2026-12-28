import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_bankswift as t


class Timed(unittest.TestCase):
    def test_order(self):
        for times, w in [((1, 2), Q(2353, 2934)), ((2, 1), Q(398, 279))]:
            a, b = t.state([1, 1, 0], times)
            self.assertEqual(Q(b, a), w)
