import unittest

import numpy as np
import rtm_carry_online_budget_stream_interval_score as m
import torch


class IntervalScoreTests(unittest.TestCase):
    def test_boundaries_and_inversion(self):
        points = np.zeros((2, 2, 25))
        points[1] = 1
        gate = m.OrderInterval(points)
        z = torch.tensor([[0.25] * 5, [0.5] * 5, [0.75] * 5], dtype=torch.float64)
        odds = torch.tensor([0.1, 0.25, 0.4, 0.75, 0.9], dtype=torch.float64).expand_as(
            z
        )
        short = torch.tensor([True, False, True, True, False])
        ctx = torch.zeros(5, dtype=torch.long), torch.ones(5)
        p = gate(ctx, z, odds, short)
        self.assertTrue(torch.equal(p[:, 1:4], z[:, 1:4]))
        self.assertTrue(torch.equal(p[:, [0, 4]], odds[:, [0, 4]]))
        torch.testing.assert_close(p + gate(ctx, z, odds, short, True), z + odds)
        bad = odds.clone()
        bad[1, 2] = 0.6
        with self.assertRaises(ValueError):
            gate(ctx, z, bad, short)
        with self.assertRaises(ValueError):
            m.OrderInterval(-points)

    def test_controls_and_decomposition(self):
        rng = np.random.default_rng(5385)
        n = 35
        raw = rng.random((3, 10, n))
        odds = np.broadcast_to(rng.random(n), (3, n)).copy()
        shorter = rng.random(n) < 0.5
        ctx = (
            torch.from_numpy(2 * rng.integers(12, size=n)),
            torch.from_numpy(rng.normal(size=n)),
        )
        q = rng.random((4, 2, 2, 25))
        q[:, :, :, 1:] *= q[:, :, :, :1]
        gates = [m.OrderInterval(p) for p in q]
        old = rng.normal(size=(3, 28, n))
        s, err = m.scores(
            gates, ctx, raw, odds, shorter, rng.random(n), rng.integers(2, size=n), old
        )
        self.assertLess(err, 1e-12)
        a, z, e = m.unpack(s.transpose(0, 2, 1), old.transpose(0, 2, 1))
        self.assertLess(e, 1e-12)
        self.assertEqual(a.shape, (3, n, 36))
        np.testing.assert_array_equal(z[:, :, -2:].sum(-1), 1)
