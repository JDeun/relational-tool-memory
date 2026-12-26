"""Check exhaustive swaps, symmetry and posterior normalization."""

import unittest

import numpy as np
import rtm_age_history_swap as swap


class Swap(unittest.TestCase):
    def test_blind(self):
        rng = np.random.default_rng(1156)
        for _ in range(32):
            x = rng.integers(5, size=16)
            s = x[swap.INDEX]
            p = swap.audit.ties(s)
            self.assertAlmostEqual((p * swap.MASK).sum(1).mean(), 0.125, places=12)
            np.testing.assert_array_equal(
                np.take_along_axis(s, swap.INDEX, 1), np.broadcast_to(x, s.shape)
            )

    def test_exact(self):
        rng = np.random.default_rng(1157)
        table = rng.uniform(0.1, 5, size=(2, 12))
        z = rng.normal(0, 4, size=(8, 16))
        bits = rng.integers(2, size=16)
        weights = swap.pairing(bits, z, table)
        full = table[bits, swap.encode(z[:, swap.INDEX])].prod(-1)
        ref = (full / full.sum(-1, keepdims=True)) @ swap.MASK
        np.testing.assert_allclose(weights, ref, atol=1e-12, rtol=0)
        np.testing.assert_allclose(weights.sum(1), 2.0, atol=1e-12, rtol=0)
