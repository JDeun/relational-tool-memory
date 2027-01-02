import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_screamer as s


class Boundary(unittest.TestCase):
    def test_line(self):
        pts = [(F(0), F(1, 2)), (F(1), F(5, 8)), (F(2), F(1))]
        line = s.hull(pts)
        self.assertEqual(len(line), 2)
        self.assertEqual(s.minimum(line, F(3, 4)), 1)
        self.assertEqual(s.value(line, 1), F(3, 4))
