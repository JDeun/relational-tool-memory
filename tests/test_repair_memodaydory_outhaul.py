"""Small channel checks without the registered sweep."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_outhaul as o


class Locality(unittest.TestCase):
    def test_single_channel(self):
        self.assertEqual(o.channel(1, 2), Q(1, 64))
        self.assertEqual(o.channel(0, 2), Q(7, 64))
        self.assertEqual(o.channel(3, 3), Q(49, 64))

    def test_tied_likelihoods(self):
        cells = {(0, None): [Q(1, 8)] * 4, (1, None): [Q(1, 8)] * 4}
        r = o.optimize(cells, Q(1, 4))
        self.assertEqual(r["change11"], Q(1, 4))
        self.assertEqual(r["corrected"], r["lost"])

    def test_duplicate_cannot_help(self):
        cells = o.observations(Q(1), "always")
        self.assertTrue(all(x == y for x, y in cells))
        self.assertEqual(o.optimize(cells, Q(0))["change11"], 0)
        self.assertEqual(o.evaluate(cells, {})["calls"], 1)

    def test_accounting(self):
        cells = {(0, None): [Q(1, 4)] * 4}
        r = o.evaluate(cells, {(0, None): Q(1)})
        self.assertEqual(r["corrected"], Q(3, 4))
        self.assertEqual(r["lost"], Q(1, 4))
        self.assertEqual(r["revised"], Q(3, 4))
        with self.assertRaises(ValueError):
            o.evaluate(cells, {(0, None): 2})
