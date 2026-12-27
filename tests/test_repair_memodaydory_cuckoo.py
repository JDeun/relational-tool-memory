"""Hand examples for the output convention and disagreement estimator."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_cuckoo as c


class TestCuckoo(unittest.TestCase):
    def test_channel_and_tie(self):
        self.assertEqual(c.means(1, -1, -1, -1), (1, -1, -2, -2, -2, -2, 0, 0, 3, -3))
        self.assertEqual(c.likelihood((1, -1, 1), (1, 2, 3)), 5 * 2 * 7)
        self.assertEqual(c.choose({1: 2, -1: 2}), 1)

    def test_identical_observed_mass(self):
        counts = {(z, y): 2 + z * y for z in c.CAUSES for y in c.SIGNS}
        p = c.apply_prior(counts, c.NEW, 1)
        q = c.apply_prior(counts, c.NEW, -1)
        self.assertEqual(c.public(p), c.public(q))
        self.assertEqual(c.output(p)[1], c.output(q)[-1])
        self.assertNotEqual(c.output(p), c.output(q))

    def test_whole_population_gain(self):
        totals = c.evaluate({1: 3, -1: 1}, -1, 1)
        self.assertEqual(totals["agree"], 3 * 25 + 7)
        totals.update(c.evaluate({1: 2, -1: 2}, 1, 1))
        result = c.metrics(totals, 8)
        self.assertEqual(result["estimated_gain"], Q(1, 4))
        self.assertEqual(result["probe_agree"] + result["probe_disagree"], Q(1, 2))
