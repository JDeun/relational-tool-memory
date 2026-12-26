import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_menkar as m


class MenkarTests(unittest.TestCase):
    def test_pair_probabilities(self):
        self.assertEqual(m.disagreements(), (Q(116, 5000), Q(143, 5000)))

    def test_no_evidence(self):
        self.assertEqual(m.bins(0)[32], (1.0, 1.0))
        self.assertEqual(m.bins(0, True)[64], (1.0, 1.0))

    def test_rounding_ties(self):
        self.assertEqual(m.index(127, 1), 1)
        self.assertEqual(m.index(1, 127), 64)
        self.assertEqual(m.index(65, 63), 32)

    def test_hard_before_rounding(self):
        self.assertEqual(m.index(501, 499), 32)
        self.assertEqual(m.index(501, 499, True), 0)

    def test_one_observation(self):
        soft, hard = m.bins(1), m.bins(1, True)
        self.assertEqual(len(soft), 65)
        self.assertEqual(soft[32], hard[0])
        self.assertEqual(soft[35], hard[64])
        self.assertAlmostEqual(soft[35][0], 0.0232)
        self.assertAlmostEqual(soft[35][1], 0.0286)

    def test_both_directions_from_mode(self):
        self.assertEqual(m.pmf(4, 2500), [q / 16 for q in (1, 4, 6, 4, 1)])
