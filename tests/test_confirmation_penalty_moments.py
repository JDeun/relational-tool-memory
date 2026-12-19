import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_penalty_moments as m
import torch


class TestMoments(unittest.TestCase):
    def test_masked_loss(self):
        gen = np.random.default_rng(5525)
        n, d = 11, 5
        z = gen.normal(size=(3, n, d))
        a = gen.random((3, n))
        y = gen.integers(2, size=n)
        w = gen.random((2, 3, n))
        mask = gen.integers(2, size=(20, n))
        stats = np.zeros((2, 2, 2, 5, d, d + 1))
        m.windows(stats, torch.from_numpy(z), a, w, y, mask, 1)
        b = gen.normal(size=d)
        self.assertFalse(stats[:, 0].any())
        for e, f, k in np.ndindex(2, 2, 5):
            group = mask[8 + 6 * e + k + 1]
            direct = (w[f] * group * ((a + z @ b - y) ** 2 - (a - y) ** 2)).sum()
            s = stats[e, 1, f, k]
            self.assertAlmostEqual(
                float(b @ s[:, :-1] @ b - 2 * b @ s[:, -1]), direct, places=11
            )
        np.testing.assert_allclose(
            m.unpack(m.pack(stats), d), stats, atol=1e-13, rtol=0
        )

    def test_counts(self):
        labs = [{"windows": np.ones((6, 8, 3)) * k} for k in range(1, 5)]
        den = m.counts(labs)
        np.testing.assert_array_equal(den[:, 0], np.array([9, 8, 7, 6]) * 12)
        labs[2]["windows"] *= 0
        np.testing.assert_array_equal(m.counts(labs)[2], den[2])

    def test_empty(self):
        with self.assertRaises(ValueError):
            m.counts([{"windows": np.zeros((6, 8, 3))}] * 4)
        with self.assertRaises(ValueError):
            m.unpack(np.zeros(123))
