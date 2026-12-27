"""Hand fixtures for the conditional signal and moment identities."""

import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_rockfowl as r


class RockfowlTests(unittest.TestCase):
    def test_negative_polarity(self):
        self.assertEqual(r.report_means(1, 1, -1, (-1, 1)), (F(7, 8), F(-3, 8)))

    def test_absent_signal_fixed_inputs(self):
        case = r.evaluate(0, ((1, 1),), ((1, F(1)),))
        self.assertEqual(case["bias"], F(-3, 16))
        self.assertEqual(case["variance"], 16 - F(9, 256))
        self.assertEqual(case["pmf"]["-3"], F(67, 128))

    def test_disabled_signal(self):
        case = r.evaluate(-1, ((1, 1), (1, -1)), ((0, F(1)),))
        self.assertEqual(case["bias"], 1)
        self.assertEqual(case["variance"], 16)

    def test_offset_asymmetry(self):
        terms = r.bias_terms(1, ((1, 1), (-1, 1)), ((1, F(1)),))
        self.assertEqual(terms["offset_signal"], F(1, 4))
