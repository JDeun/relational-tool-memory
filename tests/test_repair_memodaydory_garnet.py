"""GARNET hand checks."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_garnet as g


class SimpleBook:
    mass = 1

    def raw(self, q):
        good = (128, 0, 0, 127)
        bad = (0, 0, 0, -1)
        return good + bad if 2 * q >= 1 else bad + good


class GarnetTests(unittest.TestCase):
    def test_one(self):
        data = g.counts(Q(1, 4), 1)
        self.assertEqual(data["I"], data["C"])
        self.assertEqual(g.posterior(data, "mix", 0), Q(1, 4))

    def test_repeats(self):
        data = g.counts(Q(1, 4), 2)
        self.assertEqual(g.posterior(data, "C", 2), Q(3, 4))
        self.assertEqual(g.posterior(data, "I", 2), Q(9, 10))
        self.assertEqual(g.posterior(data, "mix", 2), Q(21, 26))

    def test_conflict(self):
        data = g.counts(Q(1, 4), 3)
        self.assertEqual(g.posterior(data, "C", 2), Q(3, 4))
        self.assertEqual(g.posterior(data, "mix", 2), Q(3, 4))

    def test_brier(self):
        data = g.counts(Q(1, 4), 2)
        blank = dict.fromkeys(["net", "F", "probe"], 0)
        policies = {
            h: {g.posterior(data, "I", k): [blank, blank] for k in range(3)}
            for h in g.USES
        }
        row = g.summarize(data, "C", "I", policies)
        self.assertEqual(row["error"], Q(1, 4))
        self.assertEqual(row["brier"], Q(21, 100))

    def test_assumption(self):
        fresh = [(2, 2), (1, 1), (1, 1), (2, 0), (0, 2)]
        linked = [(2, 2), (1, 1), (1, 1), (0, 2), (2, 0)]
        good, bad = g.plan(SimpleBook(), [fresh, linked], 1, Q(0))
        self.assertEqual(good["F"], 1)
        self.assertEqual(bad["F"], 0)
        self.assertEqual(good["net"], Q(126, 128))
        self.assertEqual(bad["net"], Q(-2, 128))
        self.assertEqual(
            g.plan(SimpleBook(), [fresh, linked], 1, Q(1, 2))[0]["probe"], 0
        )
