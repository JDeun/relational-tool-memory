"""CATBOAT hand fixtures. No calibration grid or report generation."""

import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_catboat as c


class Catboat(unittest.TestCase):
    def test_laws(self):
        for law in (*c.LAWS.values(), c.INDEPENDENT):
            self.assertEqual(sum(law), 1)
            self.assertEqual(law[1] + law[3], F(1, 3))
            self.assertEqual(law[2] + law[3], F(1, 3))
        self.assertEqual(c.score("OR", 0, c.INDEPENDENT), F(1, 9))
        self.assertEqual(c.score("XOR", 3, c.LAWS["H"]), -1)

    def test_ties(self):
        self.assertEqual(c.hit(F(0), F(1)), 0)
        rows = c.population(F(7, 12))
        self.assertEqual(c.least_squares(rows), F(1, 4))
        self.assertEqual(c.candidates(rows), [F(0), F(1, 8), F(1, 4), F(5, 8), F(1)])
        stats = c.metrics(rows, lambda r: c.mixed(r, F(1, 4)))
        self.assertEqual(stats["ties"], F(5, 16))
        self.assertEqual(stats["accuracy"], F(17, 24) - F(7, 288))

    def test_breakpoint_is_strictly_best(self):
        rows = c.population(F(13, 18))
        self.assertEqual(c.binary_opt(rows), F(1, 4))
        stats = c.metrics(rows, lambda r: c.mixed(r, F(1, 4)))
        self.assertEqual(stats["accuracy"], F(17, 24) + F(1, 216))

    def test_signed_loss(self):
        rows = c.population(F(2, 3))
        a = c.least_squares(rows)
        self.assertEqual(a, F(2, 5))
        direct = c.metrics(rows, lambda r: r.direct)
        common = c.metrics(rows, lambda r: c.mixed(r, a))
        self.assertEqual(direct["mse"] - common["mse"], F(4, 81))
        self.assertEqual(common["accuracy"], F(11, 16))

    def test_lookup(self):
        paid = c.lookup(F(2, 3), F(1, 24))
        self.assertEqual(paid["conditionalGains"]["OR-00"], F(1, 18))
        p = paid["policies"]
        self.assertEqual(p["selective"]["rate"], F(1, 8))
        self.assertEqual(p["selective"]["net"] - p["never"]["net"], F(1, 576))
