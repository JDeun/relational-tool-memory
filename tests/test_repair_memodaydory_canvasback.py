import unittest
from collections import Counter
from fractions import Fraction as Q
from itertools import combinations, product

import rtm_repair_memodaydory_canvasback as c


class Hand(unittest.TestCase):
    def test_direction_and_ties(self):
        self.assertEqual(c.policy(4, (2, 2, 0)), (c.Decision(0, 1, (0, 1)),) * 2)
        self.assertEqual(c.policy(4, (2, 2, 4)), (c.Decision(0, 1, (1, 0)),) * 2)
        self.assertEqual(c.policy(4, (2, 2, 2)), (c.Decision(0, 0, (0, 0)),) * 2)
        self.assertEqual(c.policy(4, (1, 1, 0))[1], c.Decision(0, 1, (0, 1)))

    def test_noninformative_slots(self):
        self.assertEqual(c.finite(4, (1, 1, 1), 0), {(0, 0): 64})
        self.assertEqual(c.finite(4, (1, 2, 2), 3), {(0, 0): 144})
        with self.assertRaises(ValueError):
            c.finite(4, (1, 2, 2), 5)

    def test_exact_probe(self):
        self.assertEqual(c.finite(4, (2, 2, 0), 2), {(0, 2): 6, (1, 2): 24, (2, 2): 6})

    def test_small_panel(self):
        n = 4
        counts = (1, 1, 1)
        actions = c.policy(n, counts)
        brute = Counter()
        for x, y, z in product(*(combinations(range(n), k) for k in counts)):
            h = calls = 0
            for i in range(2):
                r = int(i in x)
                stop, call, reply = actions[r ^ int(i in y)]
                h += int(reply[r ^ int(i in z)] == r) - int(stop == r)
                calls += call
            brute[h, calls] += 1
        self.assertEqual(c.finite(n, counts, 2), brute)

    def test_joint_convolution(self):
        first = {(0, 0): 1, (0, 1): 2, (1, 1): 1}
        twice = c.square(first)
        self.assertEqual(
            twice, {(0, 0): 1, (0, 1): 4, (1, 1): 2, (0, 2): 4, (1, 2): 4, (2, 2): 1}
        )
        self.assertEqual(c.statistics(twice)["utility"]["loss"], Q(1, 2))

    def test_copies(self):
        row = c.compare(4, (2, 2, 0), 1)
        self.assertEqual(row["single"]["utility"]["mean"], Q(31, 64))
        self.assertEqual(row["copies4"]["utility"]["loss"], Q(1, 2))
        self.assertEqual(row["independent4"]["utility"]["loss"], Q(1, 16))
