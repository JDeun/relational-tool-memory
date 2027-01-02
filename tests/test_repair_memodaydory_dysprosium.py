"""Small exact examples of confounding and within-block cancellation."""

import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_dysprosium as d


class TestDysprosium(unittest.TestCase):
    def test_one_independent_n(self):
        a, b, g = F(3, 4), F(-3, 4), F(1, 2)
        self.assertEqual(d.block("N", a, b, g)[(1,)], F(119, 256))
        with self.assertRaises(ValueError):
            d.block("NPC", a, b, g)

    def test_continuous_scale(self):
        x, y = (F(1, 2),) * 3, (F(1, 4), F(1, 4), F(1))
        self.assertEqual(d.law(("P", "C"), x), d.law(("P", "C"), y))
        self.assertNotEqual(d.law(("PC",), x), d.law(("PC",), y))
        self.assertNotEqual(d.law(("N",), x), d.law(("N",), y))

    def test_new_sign_breaks_cancellation(self):
        world = F(3, 4), F(-3, 4), F(0)
        independent = d.law(("P", "C"), world)
        paired = d.law(("PC",), world)
        self.assertEqual(set(independent.values()), {F(1, 4)})
        self.assertEqual(paired[(1, 1)], F(15, 64))
        self.assertEqual(d.moment(paired, (0, 1)), F(-1, 16))

    def test_reference_must_share_sign_at_zero(self):
        x = F(3, 4), F(-3, 4), F(0)
        y = F(-3, 4), F(3, 4), F(0)
        for design in (("N", "PC"), ("PC", "R")):
            self.assertEqual(d.law(design, x), d.law(design, y))
        same = d.law(("PCR",), x)
        self.assertNotEqual(same, d.law(("PCR",), y))
        self.assertEqual(d.moment(same, (0, 2)), F(1, 8))
        self.assertEqual(d.moment(same, (1, 2)), F(-2, 9))

    def test_all_moments_for_one_mixed_design(self):
        design = ("N", "PCR")
        world = F(3, 4), F(-3, 4), F(1, 2)
        distribution = d.law(design, world)
        d.validate(design, world, distribution)
        self.assertEqual(d.moment(distribution, (1, 2, 3)), F(-1, 48))
