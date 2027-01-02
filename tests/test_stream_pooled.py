import unittest

import numpy as np
import rtm_carry_online_budget_stream_pooled as m
import torch


class PooledTests(unittest.TestCase):
    def test_coefficient_identity(self):
        rng = np.random.default_rng(5377)
        for n in (1, 31):
            z, o, w = rng.random((3, 3, n))
            y = rng.integers(2, size=n)
            use = rng.integers(2, size=n).astype(bool)
            ctx = (
                torch.from_numpy(2 * rng.integers(12, size=n)),
                torch.from_numpy(rng.normal(size=n)),
            )
            k, terms = m.coefficients(ctx, z, o, y, use)
            weight = rng.random(n)
            row = m.reduce_terms(k, terms * w, weight)
            rates = rng.random(24)
            for mix in ((0, 0), (1, 1), (0, 0.75), (0.2, 0.7)):
                a = np.where(use, *mix)
                b = z.mean(0)
                raw = b + rates[k % 24] * (z - b)
                pred = o + a * (raw - o)
                direct = (((o - y) ** 2 - (pred - y) ** 2) * w * weight).sum()
                self.assertAlmostEqual(m.value(row, rates, mix), direct, places=12)

    def test_frozen(self):
        a = np.zeros((4, 2, 24))
        z = np.random.default_rng(11).random((4, 24))
        gates = m.restored(a, z)
        np.testing.assert_array_equal([g.rates.numpy() for g in gates], z)
        with self.assertRaises(ValueError):
            m.restored(a, -z)
