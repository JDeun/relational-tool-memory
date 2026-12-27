import unittest
from fractions import Fraction as Q
from itertools import product

import rtm_repair_memodaydory_stonefish as m


class SmallChecks(unittest.TestCase):
    def test_marginalize_before_multiplication(self):
        row = m.observable(Q(1, 2))
        self.assertEqual(row, (Q(1, 2), Q(7, 64), Q(25, 64)))
        self.assertEqual(sum(row), 1)

    def test_missing_is_not_negative(self):
        a, b = m.posterior_weights("selected_only", (3, 0, 0))
        self.assertEqual(a, b)
        a, b = m.posterior_weights("joint", (3, 0, 0))
        self.assertGreater(a, b)

    def test_explicit_short_words(self):
        totals = [Q(), Q()]
        for word in product(range(3), repeat=2):
            w = [m.observable(p)[word[0]] * m.observable(p)[word[1]] for p in m.PRIORS]
            totals[0] += max(w) / 2
            totals[1] += w[0] * w[1] / (2 * sum(w))
        result = m.study(2)["methods"]["joint"]
        self.assertEqual(Q(result["accuracy_exact"]), totals[0])
        self.assertLess(abs(Q(result["mse"]) - totals[1]), Q(1, 10**23))

    def test_tie_h0(self):
        s = m.Scores()
        s.add(1, (3, 2), (4, 4))
        self.assertEqual(s.hits, [3, 0])
        self.assertEqual(s.brier, [3 * m.SCALE // 4, m.SCALE // 2])
