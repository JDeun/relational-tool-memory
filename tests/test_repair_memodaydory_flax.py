import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_flax as f


class FlaxTests(unittest.TestCase):
    def test_independent_source_masks(self):
        self.assertEqual(
            f.law(1, -1, 1, 1, "both"), (F(3, 16), F(1, 16), F(9, 16), F(3, 16))
        )

    def test_second_and_none(self):
        self.assertEqual(f.law(1, -1, 1, -1, "second"), (0, 0, F(3, 4), F(1, 4)))
        self.assertEqual(f.law(1, -1, 1, -1, "none"), (0, 0, 1, 0))

    def test_shared_and_whole(self):
        self.assertEqual(
            f.law(1, 1, 1, 1, "same"), (F(1, 8), F(1, 8), F(1, 8), F(5, 8))
        )
        self.assertEqual(f.law(1, 1, 1, 1, "whole"), (F(1, 4),) * 4)

    def test_fair_devices(self):
        p = f.fair(F(1, 4), -1, "both")
        self.assertEqual(p[0] + p[3], F(17, 32))
        self.assertEqual(f.fair(1, 1, "none"), (F(1, 2), 0, 0, F(1, 2)))

    def test_reject_invalid(self):
        self.assertRaises(ValueError, f.law, 0, 1, 1, -1, "both")
        self.assertRaises(ValueError, f.law, 1, 1, 1, -1, "other")
        self.assertRaises(ValueError, f.fair, 2, -1, "both")
