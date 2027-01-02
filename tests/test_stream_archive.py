import unittest

import numpy as np
import rtm_carry_online_budget_stream_archive as m
import torch


class ArchiveTests(unittest.TestCase):
    def test_fold_and_seed_scale(self):
        rows = np.zeros((4, 2, 2, 2, 4, 2, 74))
        rows[1, 0, 1, :, 3, 1, [2, 26, 50]] = np.array([[6, 6], [2, 2], [3, 3]])
        f = m.recover(rows)
        self.assertEqual(f.shape, (4, 4, 2, 24))
        self.assertEqual(f[1, 3, 0, 0], 15)
        self.assertEqual(f[1, 3, 1, 0], 10)
        self.assertEqual(np.count_nonzero(f), 2)

    def test_score_identity(self):
        rng = np.random.default_rng(5380)
        n = 40
        first, y = rng.random((2, n))
        z, odds, w = rng.random((3, 3, n))
        ctx = torch.arange(n) % 12 * 2, torch.from_numpy(first - 0.5)
        use = np.arange(n) % 3 == 0
        k, v = m.pooled.coefficients(ctx, z, odds, y, use)
        row = m.pooled.reduce_terms(k, v, w)
        rates = rng.random((2, 24))
        s = (m.gain(first, odds, z, k, y, rates) * w).sum((1, 2))
        for i, r in enumerate(rates):
            self.assertAlmostEqual(s[1 + 2 * i] - s[0], m.pooled.value(row, r))
            self.assertAlmostEqual(s[2 + 2 * i] - s[0], m.pooled.value(row, r, (1, 1)))
