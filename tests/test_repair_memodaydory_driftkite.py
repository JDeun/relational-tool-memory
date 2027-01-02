import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_driftkite as m


class Pair(unittest.TestCase):
    def test_conditional(self):
        self.assertEqual(m.examples(1), [Q(3, 4), Q(5, 8)])

    def test_vertex(self):
        self.assertEqual(m.lookup([1, -1, -1, -1], Q(3, 5), 2), Q(-1, 80))
