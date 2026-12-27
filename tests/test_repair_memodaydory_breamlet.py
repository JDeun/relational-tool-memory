import unittest
from fractions import Fraction as Q
from itertools import product

import rtm_repair_memodaydory_breamlet as m


class SmallChecks(unittest.TestCase):
    def test_one_observation(self):
        q, e = Q(1, 3), Q(1, 5)
        self.assertEqual(m.fixed(q, e, 1), Q(3, 5))
        self.assertEqual(m.optimize(q, e, Q(1, 10), 1, 2)["first"], m.STOP)

    def test_hidden_sum(self):
        q, e = Q(2, 7), Q(1, 3)
        replies = (1, -1, 1)
        devices = (1, 1, 0)
        s = sum(replies)
        t = sum(z * (-1) ** i for z, i in zip(replies, devices, strict=True))
        for j, label in enumerate((1, -1)):
            total = Q()
            for polarities in product((1, -1), repeat=2):
                p = Q(1, 2)
                for d in polarities:
                    p *= q if d < 0 else 1 - q
                for z, i in zip(replies, devices, strict=True):
                    p *= 1 - e if z == label * polarities[i] else e
                total += p
            self.assertEqual(Q(m.mass(q, e, 3, s, t)[j], m.denominator(q, e, 3)), total)

    def test_off_grid_stopping(self):
        params = (Q(1, 5), Q(1, 6), Q(1, 50), 4)
        one = m.optimize(*params, 1)
        two = m.optimize(*params, 2)
        self.assertEqual(one["net"], two["net"])
        self.assertEqual(one["checks"], two["checks"])

    def test_completely_unknown_device(self):
        result = m.optimize(Q(1, 2), Q(1, 7), Q(), 3, 2)
        self.assertEqual(result["hit"], Q(1, 2))
        self.assertEqual(result["checks"], 0)
