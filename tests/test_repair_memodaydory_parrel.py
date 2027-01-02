"""Tiny independent arithmetic checks, no registered tool study."""

import unittest
from collections import Counter, defaultdict

import rtm_repair_memodaydory_parrel as p


class Parrel(unittest.TestCase):
    def test_posterior_vs_marginal_product(self):
        weights = p.posterior((1, 2), (2, 1), 2)
        self.assertEqual(weights, (12, 2, 8, 12))
        self.assertEqual(p.factor(weights), (280, 196, 400, 280))
        prior_product = p.posterior((1, 2), (2, 1), 0)
        self.assertNotEqual(
            p.factor(weights)[0] * sum(prior_product),
            prior_product[0] * sum(weights) ** 2,
        )

    def test_coarsening(self):
        # With three events and exactly two mismatches, the one remaining
        # pair can be either correct or wrong. The likelihood ratios differ.
        j, reduced, full = next(row for row in p.histories(3) if row[0] == 2)
        self.assertEqual(j, 2)
        self.assertEqual(reduced, (3 * 80 * 48**2, 3 * 122 * 6**2))
        self.assertNotEqual(full[0][0] * full[1][1], full[1][0] * full[0][1])

    def test_prediction_mass(self):
        # One arbitrary posterior, no fitted tool sample.
        a, b, c, d, e, f = p.predictive((3, 2, 1, 4))
        self.assertEqual(a + 2 * c + e, 128 * (13 * 5 + 10 * 5))
        self.assertEqual(b + 2 * d + f, 128 * (3 * 5 + 6 * 5))
        self.assertEqual(c, 24 * (13 * 3 + 10) + 3 * (13 * 2 + 10 * 4))

    def test_stop_ties(self):
        # Both actions and both signals have identical outcomes.
        cells = (1, 1, 1, 1, 1, 1)
        self.assertEqual(p.policy(cells), "0")
        self.assertEqual(p.score("0", cells), (4, 0, 0))

    def test_fresh_sensors(self):
        # Unregistered error rate 1/5, unnormalized denominator 80.
        cells = (36, 1, 12, 3, 4, 9)
        self.assertEqual(p.policy(cells), "0/01")
        self.assertEqual(p.policy(cells, False), "0")
        self.assertEqual(p.score("0/01", cells), (69, 80, 28))
        self.assertEqual(p.score("0/1", cells), (60, 80, 0))

    def test_integrate_same_outcomes(self):
        acc = [(defaultdict(p._zero), Counter()) for _ in p.METHODS]
        cells = tuple(128 * x for x in (36, 1, 12, 3, 4, 9))
        choices = ("0/01", "0/01", "0", "0/1", "0", "0")
        p._record(acc, choices, cells, 5)
        rows = p._summarize(acc, 5)
        self.assertEqual(rows["joint"]["accuracy"], 69 / 80)
        self.assertEqual(rows["independent"]["accuracy"], 64 / 80)
        self.assertEqual(rows["disagreementOnly"]["differentTree"], 1)
        self.assertEqual(rows["marginalMeans"]["differentTree"], 0)
