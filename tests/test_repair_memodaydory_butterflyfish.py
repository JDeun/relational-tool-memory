import unittest
from fractions import Fraction as Q
from itertools import product

import rtm_repair_memodaydory_butterflyfish as m


class SmallChecks(unittest.TestCase):
    def test_null_fair_on_discordance(self):
        x, y, z = m.rates(Q(1, 10), Q(1, 5), Q())
        law = m.increments(x, y, z)
        self.assertEqual(law[1, 1, 0], law[0, 0, 1] + law[2, 0, 1])
        self.assertEqual(sum(law.values()), 1)

    def test_crossing_integer_scale(self):
        for t, x, i, j in (
            (1, 0, 0, 0),
            (4, 8, 0, 0),
            (5, 10, 0, 3),
            (6, 6, 6, 0),
            (7, 13, 1, 2),
        ):
            a = Q(3**x, 2 ** (2 * t))
            b = Q(3**i, 2 ** (i + j))
            k = m.pack(x, i, j, 7)
            for rule, ratio in (("x", a), ("discordant", b), ("mixture", (a + b) / 2)):
                self.assertEqual(bool(m.crossing_mask(rule, 7, t)[k]), ratio >= 20)

    def test_toy_stopping_distribution(self):
        law = {(2, 0, 0): Q(1, 3), (0, 0, 1): Q(2, 3)}
        for rule in m.RULES:
            hit = cost = Q()
            for path in product(law, repeat=6):
                p = Q(1)
                for step in path:
                    p *= law[step]
                a = b = Q(1)
                for t, (x, i, j) in enumerate(path, 1):
                    a *= Q(3**x, 4)
                    b *= Q(3**i, 2 ** (i + j))
                    if {"x": a, "discordant": b, "mixture": (a + b) / 2}[rule] >= 20:
                        hit += p
                        break
                cost += p * t * 8
            self.assertEqual(m.evaluate(rule, law, (48,)), ((48, hit, cost),))
