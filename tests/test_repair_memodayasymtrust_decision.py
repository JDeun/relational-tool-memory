"""Threshold cases and exact support of the asymmetric source decision."""

import unittest
from fractions import Fraction
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayasymtrust_seal as seal
from rtm_repair_memodayasymtrust_bound import limits
from rtm_repair_memodayasymtrust_score import decision


class Trust(unittest.TestCase):
    def test_support(self):
        peaks = limits()
        self.assertEqual(len(peaks), 105)
        high = max(p for p, j in peaks.values())
        self.assertGreater(high, Fraction(2, 3))
        self.assertLess(high, Fraction(3, 4))

    def test_ties_keep_old(self):
        old = np.array([[1, -1, 1, -1]])
        p = np.array(
            [[[[[0.5, np.nextafter(0.5, 1.0), 0.75, np.nextafter(0.75, 1.0)]]]]]
        )
        key = np.zeros_like(p, dtype=int)
        with patch.object(seal, "routes", return_value=(np.array([[1, 0, 0]]), key)):
            ix = seal.choose(old, None, None, p)
        np.testing.assert_array_equal(
            ix.reshape(3, 4), [[5, 5, 3, 5], [5, 3, 5, 5], [5, 3, 5, 3]]
        )

    def test_cost_per_site(self):
        old = np.ones((512, 32), int)
        truth = np.ones((512, 2, 32), int)
        truth[:, :, 0] = -1
        ix = np.full((3, 512, 3, 2, 4, 32), 2, np.uint8)
        ix[0, ..., :2] = 0
        ix[1, ..., 0] = 0
        out = decision(old, truth, ix)
        np.testing.assert_array_equal(out["loss"][:, 0], [3, 0, 1])
        self.assertTrue(out["cheaper"])
