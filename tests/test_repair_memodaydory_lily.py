import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_lily as l


class TestLily(unittest.TestCase):
    def test_full_agreement(self):
        law = l.pair_law({(1, 1, 1, 1): Q(1)}, "HL")
        self.assertEqual(law, (0, 0, 0, 1))
        self.assertEqual(l.correlation(law), 1)

    def test_opposed_sources(self):
        law = l.pair_law({(1, -1, 1, -1): Q(1)}, "HL")
        self.assertEqual(law, tuple(Q(x, 16) for x in (3, 1, 9, 3)))
        self.assertEqual(l.correlation(law), Q(-1, 4))

    def test_axis_orientation(self):
        self.assertEqual(
            l.recover((0, 1, 0, 0)), tuple(Q(x, 4) for x in (-3, 9, 1, -3))
        )

    def test_unknown(self):
        with self.assertRaises(ValueError):
            l.pair_law({}, "AA")

    def test_point_moments(self):
        self.assertEqual(l.moments({(-1, 1, -1, -1): Q(1)}), ((1, 1, -1, -1), (-1, 1)))
