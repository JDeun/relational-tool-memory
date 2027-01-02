"""Synthetic exact values for pooled best responses and frozen decision rules."""

import unittest
from fractions import Fraction

import numpy as np
from rtm_repair_smallmix_check import exact


class ExactCheck(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7284)
        self.index = rng.permutation(np.repeat(list(np.ndindex(8, 2, 2)), 4, axis=0))
        self.correct = 1 - 2 * self.index[:, 2]
        self.state = np.zeros((17, 4, 2, 2, 2, 16), np.int8)
        self.raw = np.zeros((13, 128, 83), np.int8)
        self.counts = np.zeros((4, 16, 5), np.int64)
        self.counts[:, :, 2] = 4096
        self.mix = np.zeros(82, np.int64)
        self.mix[:2] = [1, 2]

    def check(self, low, high):
        bounds = exact(self.index, self.state, self.raw, self.counts, self.mix)
        self.assertIsInstance(bounds[0], Fraction)
        self.assertIsInstance(bounds[1], Fraction)
        self.assertEqual(bounds, (low, high))

    def test_policy_minimum_includes_omitted_settings(self):
        self.counts[:, :, 1:3] = [1024, 3072]
        self.raw[1, :, 1] = -self.correct
        self.raw[5, :, 2:] = -self.correct[:, None]
        self.check(Fraction(1, 8), Fraction(1, 3))
        self.raw[5, :, -1] = self.correct
        self.check(0, Fraction(1, 3))
        self.mix[:2] = [8, 8]
        self.check(0, Fraction(1, 4))

    def test_exact_binomial_calibration_and_probe(self):
        self.state[:] = 1
        self.state[7, 0, 1, 0, 1] = 0
        self.raw[5, :, 0] = self.correct
        self.raw[5, :, 1:] = -self.correct[:, None]
        # Binomial coefficient C(16,7)=11440. The calibration disagreement
        # rate is twice the chance of the specific mixed target pair (0,1).
        numerator = sum(
            11440 * (2 * z) ** 7 * (100 - 2 * z) ** 9 * z * 7 for z in (16, 12, 8, 4)
        )
        probability = Fraction(numerator, 5 * 100**17 * 20)
        self.check(probability, probability)

    def test_pooled_reversals_and_one_record_actions(self):
        self.raw[1, :, 0] = 1
        self.raw[5, :, 0] = -1
        self.check(0, 0)
        self.state[:] = 2
        self.state[..., 9] = 3
        self.raw[[10, 12], :, 0] = self.correct
        self.raw[[9, 11], :, 0] = -self.correct
        self.counts[:, :, 2] = 0
        self.counts[:, :, 3] = 4096
        self.check(Fraction(7, 16), Fraction(1, 2))

    def test_validation(self):
        for array, bad in (
            (self.mix, 16),
            (self.counts, 1),
            (self.state, 4),
            (self.raw, -2),
            (self.index, 8),
        ):
            old = array.flat[0]
            array.flat[0] = bad
            with self.assertRaises(ValueError):
                exact(self.index, self.state, self.raw, self.counts, self.mix)
            array.flat[0] = old
        for invalid in (self.mix * 0, self.mix.astype(float), -self.mix, self.mix[:-1]):
            with self.assertRaises(ValueError):
                exact(self.index, self.state, self.raw, self.counts, invalid)
