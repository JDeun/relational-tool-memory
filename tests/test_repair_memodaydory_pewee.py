"""Small exact cases, with no trial histories from the evaluation."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_pewee as p


class FilterChecks(unittest.TestCase):
    def test_emissions(self):
        self.assertEqual(p.DISAGREE, (Q(7, 32), Q(13, 98)))
        self.assertEqual(p.BOTH_WRONG, (Q(1, 64), Q(23, 392)))
        self.assertEqual(p.BOTH_RIGHT, (Q(49, 64), Q(317, 392)))
        self.assertEqual(p.posterior(Q(0)), Q(49, 76))
        self.assertEqual(p.posterior(Q(1)), Q(317, 938))

    def test_unobserved_transition(self):
        mass = p.state_mass((1,), Q(1, 4))
        self.assertEqual(mass, (Q(7, 64), Q(13, 196)))
        self.assertEqual(p.forecast(mass, Q(1, 4)), Q(967, 2204))
        self.assertEqual(p.split(mass, Q(1, 4))["change"], (Q(13, 784), Q(7, 256)))
        self.assertEqual(p.predictions((1,), Q(1, 4))["static"], Q(208, 551))

    def test_window(self):
        h = Q(1, 4)
        long = p.predictions((0, 1, 1), h)
        self.assertEqual(long["recent"], p.predictions((1, 1), h)["filter"])
        self.assertNotEqual(long["recent"], long["filter"])
        self.assertEqual(p.predictions((0, 1, 1), Q(1, 2))["filter"], Q(1, 2))

    def test_ties(self):
        cut = Q(539, 1755)
        self.assertEqual(p.posterior(cut), Q(1, 2))
        row = p.score((Q(1), Q(0)), {"filter": cut, "static": Q(1, 2), "recent": Q(0)})
        self.assertEqual(row["static"]["identified"], 1)
        self.assertEqual(row["filter"]["negative_rate"], 0)
        self.assertEqual(row["recent"]["flip_vs_static"], row["both"])

    def test_summary(self):
        rows = [
            p.score(p.state_mass((i,), Q(0)), p.predictions((i,), Q(0))) for i in (0, 1)
        ]
        result = p.summarize(rows)
        self.assertEqual(result["mass"], 1)
        stats = result["conditional"]
        self.assertEqual(stats["filter"]["identified"], Q(7, 64) + Q(85, 196))
        self.assertEqual(stats["filter"]["posterior_negative"], stats["truth_negative"])
        self.assertEqual(
            p.summarize([p.score((Q(0), Q(0)), p.predictions((), Q(0)))])[
                "conditional"
            ],
            None,
        )
        self.assertEqual(p.balanced([1, 2, 3, 4, 5]), 15)
