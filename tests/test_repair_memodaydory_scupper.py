"""Small SCUPPER hand examples without any registered study."""

import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_scupper as s


class Scupper(unittest.TestCase):
    def test_likelihoods(self):
        rows = list(s.histories(2, F(1, 5)))
        self.assertEqual(rows[0], (0, (1 - F(17, 25) ** 2) / 2))
        self.assertEqual(rows[1][0], F(25, 41))
        self.assertEqual(rows[-1][0], F(25, 26))
        self.assertEqual(sum(w for _, w in rows), 1)

    def test_transition(self):
        self.assertEqual(s.transfer(F(4, 5), F(1, 6)), F(3, 10))
        self.assertEqual(s.transfer(F(1, 5), F(1, 2)), F(1, 2))

    def test_impossible_probes(self):
        self.assertEqual(s.update(F(2, 5), F(1), 1), 0)
        self.assertEqual(s.update(F(2, 5), F(1), 2), 0)
        self.assertEqual(s.update(F(2, 5), F(1, 2), 3), F(5, 7))

    def test_threshold_and_reordering(self):
        answer = s.read(F(1, 3), F(1, 4), 0)
        self.assertEqual(answer.disjunction, 1)
        self.assertEqual(answer.best_accuracy, F(1, 2))
        self.assertEqual(answer.p11, F(1, 6))
        self.assertEqual(s.read(F(1, 3), F(1, 4), 3).p11, F(1, 2))

    def test_conditional_value(self):
        initial, updated, gain = s.plan(F(1, 3), F(2, 5), 0)
        self.assertEqual(initial.disjunction, 0)
        self.assertEqual([u.disjunction for u in updated], [0, 1, 1, 0])
        self.assertEqual(gain, F(4, 135))
        self.assertEqual(s.plan(F(1, 3), F(281, 2000), 0)[2], s.COST)
        self.assertEqual(s.plan(F(1, 3), F(719, 800), 0)[2], s.COST)

    def test_independent_probe(self):
        # With random latent bits, knowing the mechanism does not reveal
        # a particular new error. An independent probe never helps here.
        scores = s._performance(F(1, 5), F(0), F(0))
        self.assertEqual(scores["never"]["orAccuracy"], F(41, 50))
        self.assertEqual(scores["selective"]["probe"], 0)
        self.assertEqual(scores["always"]["net"], F(41, 50) - s.COST)
