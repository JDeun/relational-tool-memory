import unittest
from fractions import Fraction as Q
from itertools import product

import rtm_repair_memodaydory_betta as m


class SmallChecks(unittest.TestCase):
    def test_actual_drift_cancels(self):
        for g in (-1, 1):
            x, y = m.responses(1, -1, -1, g, (1, -1, -1, -1))
            self.assertEqual(x, g)
            self.assertEqual(x * y, 1)

    def test_short_histograms(self):
        data = m.sampling(3, Q(2, 3), Q(1, 5))
        first = second = Q()
        for signs in product((-1, 1), repeat=3):
            weight = Q(3, 5) ** signs.count(1) * Q(2, 5) ** signs.count(-1)
            estimate = (1 - Q(sum(signs), 2)) / 2
            first += weight * estimate
            second += weight * estimate**2
        self.assertEqual(data.raw, m.Moments(first, second))

    def test_half_loss_for_tie(self):
        data = m.sampling(2, Q(1, 2), Q(0))
        self.assertEqual(data.tie, Q(1, 2))
        self.assertEqual(m.score(data, Q(1, 3)).direction_loss, Q(1, 2))
        self.assertIsNone(m.score(data, Q(1, 2)).direction_loss)

    def test_off_grid_bias(self):
        result = m.compare(Q(1, 3), Q(1, 5), 12)
        self.assertEqual(result["x"].raw_bias, Q(1, 15))
        self.assertEqual(result["xy"].raw_bias, 0)
