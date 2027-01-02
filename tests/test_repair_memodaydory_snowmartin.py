import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_snowmartin as m


class Deadline(unittest.TestCase):
    def test_sign(self):
        t = m.study()
        self.assertEqual(t["example"], [Q(-1, 10), Q(1, 8), Q(-1, 40)])
        self.assertGreater(t["informative"][1], 0)

    def test_support(self):
        self.assertEqual(m.study()["range"], [Q(-7, 40), Q(13, 40)])
