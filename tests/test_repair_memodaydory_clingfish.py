import unittest
from fractions import Fraction as Q
from itertools import product
from math import prod

import rtm_repair_memodaydory_clingfish as m


class SmallChecks(unittest.TestCase):
    def test_explicit_mass(self):
        events = (0, 1, 3, 5, 9, 15)
        outcomes = []
        for table in product((-1, 1), repeat=8):
            weight = 36
            if table in m.OLD:
                weight += 7 * 256 * (m.OLD.index(table) + 1)
            weight *= prod(7 if (table[e // 2] > 0) == e % 2 else 1 for e in events)
            outcomes.append((table, weight))
        hits = sum(
            max(sum(w for t, w in outcomes if t[i] == s) for s in (-1, 1))
            for i in range(8)
        )
        self.assertEqual(m.terminal(events), m.Mass(sum(w for _, w in outcomes), hits))

    def test_opposite_reports(self):
        h = (0, 2, 5, 6, 7, 12)
        old = m.terminal(h)
        new = m.terminal(h + (14, 15))
        self.assertEqual(new, m.Mass(7 * old.total, 7 * old.hits))

    def test_cost_tie(self):
        stop = m.Plan((-1, -1, -1), 5, 0)
        buy = m.Plan((0, -1, -1), 6, 3)
        self.assertEqual(m.best([buy, stop], Q(1, 3)), stop)

    def test_extra_history_and_price(self):
        row = m.evaluate((0, 1, 3, 5, 9, 15), Q(2))
        self.assertEqual(row["plans"]["adaptive"], row["plans"]["stop"])
        self.assertEqual(row["plans"]["fixed_two"].calls, 2 * row["denominator"])
