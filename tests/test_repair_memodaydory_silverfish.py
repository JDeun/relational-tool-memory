import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_silverfish as m


class SmallChecks(unittest.TestCase):
    def test_one_read(self):
        rates = (Q(1, 3), Q(1, 5))
        self.assertEqual(m.posterior(rates, (1, 0)), Q(5, 8))
        self.assertEqual(m.posterior(rates, (-1, 0)), Q(3, 8))

    def test_cancellation(self):
        q = Q(1, 5)
        x, y = m.masses(q, 4, 3)
        self.assertEqual(Q(x, y), m.odds(q, 2))
        self.assertEqual(m.odds(q, 2) * m.odds(q, -2), 1)

    def test_zero_vote(self):
        labels = m.answers((Q(1, 3), Q(1, 10)), (-1, 0))
        self.assertEqual(labels["prior_vote"], 1)
        self.assertEqual(labels["prior_neutral"], -1)
        self.assertEqual(labels["map"], -1)

    def test_integrated_tied_group(self):
        rates = (Q(1, 5), Q(1, 5))
        data = m.statistics(rates, 7)
        self.assertEqual(data["second_tie"]["probability"], Q(7, 32))
        self.assertEqual(data["all"]["conditional"]["sum"]["map_gain"], 0)
