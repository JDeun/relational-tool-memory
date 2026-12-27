import unittest
from random import Random

import rtm_repair_memodaydory_piedfalcon as p


class Actual(unittest.TestCase):
    def test_report(self):
        a = p.Tool(-1)
        self.assertEqual(a.execute(1, 2, -1), 1)
        self.assertEqual(a.verify(), -1)

    def test_reverse(self):
        item = p.case(Random(43909993), "N", 3)
        h, trace = p.repair(item, p.m.MIX)
        self.assertEqual(len(h), 3)
        self.assertNotEqual(trace[0][0], trace[1][0])
