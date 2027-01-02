import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_dawnjacana as m


class History(unittest.TestCase):
    def test_neutral(self):
        self.assertEqual(m.block((Q(1), Q(1)), Q(0), "matrix"), (Q(17, 8), Q(9, 8)))

    def test_fix(self):
        self.assertEqual(m.trace((Q(1), Q(-1)), (-1, 1), "direct", (1, 0))[0], (1, 0))
