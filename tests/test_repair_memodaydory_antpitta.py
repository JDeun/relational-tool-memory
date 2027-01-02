"""Small exact checks for ordinary and interventional allocations."""

import unittest
from itertools import product

import rtm_repair_memodaydory_antpitta as a


class Identification(unittest.TestCase):
    def test_observational_aliases(self):
        self.assertEqual(a.signs(1, -1, False), a.signs(-1, 1, False))
        self.assertEqual(a.signs(1, 1, True), a.signs(-1, 1, True))
        self.assertEqual(
            a.ambiguity_limit(False), {"pair": 12, "C": 12, "E": 12, "CE": 16}
        )
        self.assertEqual(
            a.ambiguity_limit(True), {"pair": 12, "C": 12, "E": 16, "CE": 12}
        )

    def test_no_observations(self):
        self.assertEqual(a.allocation(0, 0), {"pair": 9, "C": 12, "E": 12, "CE": 10})

    def test_one_ordinary_two_forced(self):
        # Directly sum all 8 ordered paths without grouping by counts.
        totals = dict.fromkeys(a.TARGETS, 0)
        for bits in product((1, -1), repeat=3):
            weights = {}
            for c, e in a.LAWS:
                w = (2 + c) * (2 + e)
                for i, b in enumerate(bits):
                    w *= 4 + b * c * e if i < 1 else 4 + 2 * b * e
                weights[c, e] = w
            totals["pair"] += max(weights.values())
            for key, fn in (
                ("C", lambda c, e: c),
                ("E", lambda c, e: e),
                ("CE", lambda c, e: c * e),
            ):
                pos = sum(w for (c, e), w in weights.items() if fn(c, e) > 0)
                totals[key] += max(pos, sum(weights.values()) - pos)
        self.assertEqual(a.allocation(3, 2), totals)
