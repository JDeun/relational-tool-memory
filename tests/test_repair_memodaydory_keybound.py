"""Test the source-only argument without inspecting prior language panels."""

import unittest
from fractions import Fraction as F

import numpy as np
from rtm_repair_memodaydory_keybound import ceiling, compare, gain, pairs, value


class Bound(unittest.TestCase):
    def test_increment(self):
        self.assertEqual(gain(F(1, 32), F(12, 32), (1,)), 0)
        self.assertEqual(gain(F(12, 32), F(1, 32), (1,)), F(31, 1568))
        self.assertEqual(gain(F(12, 32), F(1, 32), (0,)), 0)
        self.assertEqual(ceiling(False)[0], F(215, 8))
        self.assertEqual(ceiling(True)[0], F(217, 8))

    def test_reversal(self):
        target = np.tile([True, False], (8, 4, 1))
        scores = np.stack([np.where(target, 2.0, 0.0), np.zeros(target.shape)])
        self.assertEqual(pairs(scores, target), [(64, 0), (32, 32)])
        self.assertEqual(value(F(21, 2), (64, 0)), F(21, 2))
        self.assertEqual(value(F(21, 2), (0, 64)), F(43, 2))
        scores[1, 0, 0, 1] = np.nan
        with self.assertRaises(ValueError):
            pairs(scores, target)

    def test_equal_is_not_superior(self):
        caps = {"fair": F(26), "more": F(27)}
        refs = {"baseline": F(26)}
        a = compare((60, 20), (60, 20), refs, caps)["baseline"]
        self.assertEqual(a["ruledOut"], {"fair": True, "more": False})
        self.assertEqual(a["breakEvenSourceHits"], "26")
        with self.assertRaises(ValueError):
            compare((60, 20), (20, 60), refs, caps)
