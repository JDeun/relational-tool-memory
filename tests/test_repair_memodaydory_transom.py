import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_transom as t


class TransomTests(unittest.TestCase):
    def test_no_information(self):
        for q, r in ((F(1, 2), F(1, 4)), (F(1, 8), F(1, 16))):
            row = t.evaluate(q, r)
            self.assertEqual(row["errorGivenZ"], (F(1, 4), F(1, 4)))
            self.assertEqual(row["brierDrop"], 0)
            self.assertEqual(row["gainGivenX"], [0, 0])

    def test_only_probability_improves(self):
        row = t.evaluate(0, 0)
        self.assertEqual(row["errorGivenZ"], (F(1, 3), F(0)))
        self.assertEqual(row["policies"]["always"]["brier"], F(1, 6))
        self.assertEqual(row["policies"]["always"]["accuracy"], F(3, 4))
        self.assertEqual(row["policies"]["selective"]["rate"], 0)

    def test_negative_at_tie(self):
        joint = t.population(F(1, 4), F(1, 4))
        for x in (0, 1):
            _, scores, gain = t.conditional(joint, x)
            self.assertEqual(scores[1], F(1, 2))
            self.assertEqual(t.decide(scores[1]), 0)
            self.assertEqual(gain, 0)
        row = t.evaluate(F(1, 4), F(1, 4))
        self.assertEqual(row["policies"]["always"]["ties"], F(3, 8))

    def test_cost_tie_no_purchase(self):
        row = t.evaluate(0, F(9, 64))
        self.assertEqual(row["gainGivenX"], [t.COST, t.COST])
        self.assertEqual(row["policies"]["selective"], row["policies"]["ignore"])

    def test_known_nuisance_reveals_fault(self):
        for q in (0, 1):
            row = t.evaluate(q, F(1, 4))
            self.assertEqual(row["gainGivenX"], [F(1, 4)] * 2)
            self.assertEqual(row["policies"]["selective"]["net"], F(31, 32))
            self.assertEqual(row["policies"]["always"]["brier"], 0)
