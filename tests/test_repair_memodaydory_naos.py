"""Exact short equations for independent and shared links."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_naos as a


class NaosTest(unittest.TestCase):
    def test_repeat_original(self):
        rows = a.event(1, (1,))
        self.assertEqual(rows[1, 1], Q(3 * 49**2 + 37**2, 4 * 50**2))
        self.assertEqual(a.moment(rows, (0, 1)), 1)

    def test_repeat_fresh(self):
        rows = a.event(-1, (0,))
        self.assertEqual(rows[1, 1], Q(40**2, 50**2))
        self.assertEqual(a.moment(rows, (0, 1)), Q(1, 4))

    def test_two_draws(self):
        p = Q(1, 2)
        self.assertEqual(a.links(p, p, "call", 1)[1, 1], Q(1, 8))
        self.assertEqual(a.links(p, p, "event", 1)[1, 1], Q(1, 4))
        self.assertEqual(a.links(p, p, "event", 2)[1, 1], Q(1, 8))
        self.assertEqual(a.links(p, p, "history", 2)[1, 1], Q(1, 4))

    def test_no_identification_at_zero(self):
        obs = {"y01": Q(1, 4), "y12": Q(1, 4), "y0123": Q(1, 16)}
        self.assertFalse(a.identify(obs, "call")["identified"])

    def test_tv(self):
        result = a.compare({0: Q(2, 3), 1: Q(1, 3)}, {0: Q(1, 3), 1: Q(2, 3)})
        self.assertEqual(result, {"tv": Q(1, 3), "hit": Q(2, 3)})

    def test_recover(self):
        obs = {"y01": Q(5, 8), "y12": Q(7, 16), "y0123": Q(25, 64)}
        result = a.identify(obs, "call")
        self.assertEqual((result["alpha"], result["eta"]), (1, Q(1, 2)))
