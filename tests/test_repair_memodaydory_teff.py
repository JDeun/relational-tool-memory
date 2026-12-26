import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_teff as t


class TeffTests(unittest.TestCase):
    def test_perfect_device_with_always_opposite_state(self):
        out = t.joint(16, 0, -1, 1)
        self.assertEqual(out["law"], [0, F(1, 2), F(1, 2), 0])
        self.assertEqual(out["correlation"], -1)
        self.assertEqual(out["match"], 0)

    def test_only_source(self):
        out = t.joint(0, 16, 1, F(1, 2))
        self.assertEqual(out["law"], [F(3, 8), F(1, 8), F(1, 8), F(3, 8)])
        self.assertEqual(out["match"], F(3, 4))
        with self.assertRaises(ValueError):
            t.joint(9, 9, 1, 0)

    def test_biased_single_arm(self):
        out = t.risk(F(1, 4), F(1, 2), (F(1, 4),), 4)
        self.assertEqual(out["mean"], F(1, 2))
        self.assertEqual(out["bias"], F(1, 4))
        self.assertEqual(out["variance"], F(15, 16))
        self.assertEqual(out["mse"], 1)

    def test_independent_arms(self):
        out = t.risk(F(1, 2), 1, (F(1, 2), 0), 7)
        self.assertEqual(out["pairs"], 14)
        self.assertEqual(out["bias"], 0)
        self.assertEqual(out["mse"], F(1, 4))
