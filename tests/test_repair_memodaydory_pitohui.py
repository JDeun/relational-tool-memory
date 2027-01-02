"""Hand cases only for PITOHUI."""

import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_pitohui as p


class PitohuiTests(unittest.TestCase):
    def test_prior(self):
        self.assertEqual(
            p.optimal_hits(0, 0), {"R": F(1, 2), "H": F(1, 2), "joint": F(1, 4)}
        )

    def test_one_channel(self):
        self.assertEqual(
            p.optimal_hits(1, 0), {"R": F(1, 2), "H": F(1, 2), "joint": F(7, 16)}
        )
        self.assertEqual(
            p.optimal_hits(0, 1), {"R": F(1, 2), "H": F(7, 8), "joint": F(7, 16)}
        )

    def test_double_error_preserves_relation(self):
        self.assertEqual(
            p.optimal_hits(1, 1), {"R": F(50, 64), "H": F(7, 8), "joint": F(49, 64)}
        )

    def test_unknown_polarity(self):
        limit = p.unknown_direction_limit()
        self.assertEqual(limit["R"], F(1, 2))
        by_sign = {(g["RH"], g["BH"]): g["states_RHB"] for g in limit["classes"]}
        self.assertEqual(by_sign[1, -1], [(-1, -1, 1), (1, 1, -1)])
