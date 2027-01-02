"""Causal response pairing and exact fallback for the one-lookup policy."""

import unittest

import numpy as np
import rtm_carry_delivery_paired as paired
import torch


class PairTests(unittest.TestCase):
    def test_other_bit(self):
        indices = paired.data.INDEX
        for j, idx in enumerate(indices):
            np.testing.assert_array_equal(
                paired.siblings()[idx], idx[np.arange(256) ^ (1 << j)]
            )

    def test_only_paired_affected(self):
        s = np.full(254, 3.0)
        s[6] = 1.0
        delta = paired.adjust(s)
        np.testing.assert_array_equal(np.flatnonzero(delta), [6, 10])
        self.assertAlmostEqual(delta[6], -4 / 4.0001)
        self.assertAlmostEqual(delta[10], 4 / 4.0001)

    def test_equal_exact_threshold(self):
        x = torch.zeros(1, 254, 2, 8, dtype=torch.float64)
        x[0, :, 1, 5] = 0.01
        delta = paired.adjust(np.ones((1, 254)))
        self.assertTrue((paired.choose(x, delta) == 0).all())
        x[0, :, 1, 5] = np.nextafter(0.01, 0)
        self.assertTrue((paired.choose(x, delta) == 7).all())

    def test_branch_timing(self):
        x = torch.zeros(1, 254, 2, 8, dtype=torch.float64)
        x[0, 2:6, 1, 5] = 0.009
        s = np.zeros(254)
        s[2:6] = [1, -1, -1, 1]
        rank = paired.choose(x, paired.adjust(s))[0]
        np.testing.assert_array_equal(rank, np.tile([1, 7, 7, 1], 64))
