import unittest

import numpy as np
import rtm_carry_online_budget_stream_transfer as m
import torch


class TransferTests(unittest.TestCase):
    def test_endpoints_and_cells(self):
        p = torch.zeros(2, 25, dtype=torch.float64)
        p[0] = 1
        p[1, 0] = 0.6
        p[1, 2] = 0.35
        z = torch.tensor([[0.1, 0.1], [0.3, 0.3], [0.8, 0.8]], dtype=torch.float64)
        odds = torch.full_like(z, 0.7)
        ctx = (torch.zeros(2, dtype=torch.long), torch.ones(2))
        short = torch.tensor([True, False])
        model = m.DurationOrder(p)
        y = model(ctx, z, odds, short)
        torch.testing.assert_close(y[:, 0], z[:, 0])
        torch.testing.assert_close(
            y[:, 1], torch.tensor([0.52, 0.52, 0.66], dtype=torch.float64)
        )
        torch.testing.assert_close(model(ctx, z.roll(1, 0), odds, short), y.roll(1, 0))
        p[1, 1] = 0.9
        with self.assertRaises(ValueError):
            m.DurationOrder(p)
        with self.assertRaises(ValueError):
            model(ctx, z, odds, short.long())

    def test_controls_are_separate(self):
        raw = np.random.default_rng(3).random((3, 10, 4))
        use = np.ones(4, dtype=bool)
        ctx = (torch.zeros(4, dtype=torch.long), torch.ones(4))
        group = [m.DurationOrder(np.ones((2, 25))) for _ in range(4)]
        group[1] = m.DurationOrder(np.zeros((2, 25)))
        odds = np.full((3, 4), 0.81)
        p = m.predict(group, ctx, raw, odds, use)
        np.testing.assert_allclose(
            p[:, [0, 1, 3, 4, 5, 6, 8, 9]], raw[:, [0, 1, 2, 4, 3, 8, 0, 9]]
        )
        np.testing.assert_allclose(p[:, 2], odds)
        np.testing.assert_allclose(
            p[:, 7], np.broadcast_to(raw[:, 0].mean(0), odds.shape)
        )
