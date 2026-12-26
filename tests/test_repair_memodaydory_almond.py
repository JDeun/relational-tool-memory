import unittest
from fractions import Fraction

import rtm_repair_memodaydory_almond as a


class AlmondTests(unittest.TestCase):
    def test_error(self):
        z = (1, -1, 1, -1)
        self.assertEqual(a.response((0, 0, 0), z), 27)
        self.assertEqual(a.response((0, 0, 1), z), 15)
        self.assertEqual(a.response((1, 1, 1), z), 19)

    def test_totals(self):
        w = a.prior(Fraction(1, 5))
        self.assertEqual(sum(w), 125)
        for z in a.CONTROL:
            self.assertEqual(a.add(*a.children(w, z)), tuple(32 * v for v in w))
        self.assertEqual(
            sum(a.front(h, *xy) for h in a.HIST for xy in a.PAIRS), 4 * 16**3
        )

    def test_known(self):
        one = (1, 0, 0, 0, 0, 0, 0, 0)
        self.assertEqual(a.plan(one, 1, "adaptive")[0], a.CONTROL[0])
        self.assertEqual(
            a.plan(one, 1, "passive")[1], tuple(v * 32 for v in a.final(one))
        )
