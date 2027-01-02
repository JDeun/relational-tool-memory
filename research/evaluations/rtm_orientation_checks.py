"""Tests for canonical read count, tie handling and early commitment."""

import unittest

import numpy as np
import rtm_exchange_transfer_score as transfer
import rtm_orientation_internal as internal
import torch

update = internal.update


class Canonical(unittest.TestCase):
    def test_ties(self):
        tie = torch.tensor([[[0.5, 0], [0, 0.5], [0, 0]]])
        prior = torch.tensor([[[0.75, 0], [0, 0.25], [0, 0]]])
        self.assertEqual(update.direction(prior, tie).item(), -1)
        self.assertEqual(update.direction(tie, tie).item(), 0)
        score = torch.tensor([[8.0, 2.0, -2.0]])
        self.assertAlmostEqual(
            update.forecast(tie, score, update.direction(tie, tie)).item(), 0.5
        )

    def test_three_reads(self):
        gen = torch.Generator().manual_seed(993)
        x = torch.rand(32, 3, 2, generator=gen)
        x /= x.sum((1, 2), keepdim=True)
        prev = x.roll(1, 0)
        w = torch.zeros(8, 8, requires_grad=True)
        fixed = torch.randn(64, generator=gen)
        calls = []

        def read(m, d, a):
            def odds(matrix):
                calls.append(len(m))
                return (update.fit.train.write.write(m, d, matrix, True) @ fixed).tanh()

            return odds(a) - odds(torch.zeros_like(a))

        s, u = update.read(read, prev, x, w)
        self.assertEqual(calls, [96, 96])
        self.assertFalse(s.any())
        update.forecast(x, s, u).sum().backward()
        self.assertGreater(float(w.grad.norm()), 0.0)
        s, u = update.read(read, prev, x, w.grad)
        t, v = update.read(read, prev.flip(-1), x.flip(-1), w.grad)
        torch.testing.assert_close(s, t, atol=0, rtol=0)
        p = update.forecast(x, s, u)
        q = update.forecast(x.flip(-1), t, v)
        torch.testing.assert_close(p + q, torch.ones_like(p), atol=1e-12, rtol=0)

    def test_transfer_no_gain(self):
        x = np.full((128, 64), 0.5)
        keys = (
            "linear",
            "bilinear",
            "removed",
            "outcomeShared",
            "outcomeLinear",
            "outcomeBilinear",
            *transfer.transfer.joint.NAMES,
        )
        t = np.arange(128) % 2 == 0
        phases = np.arange(x.size).reshape(x.shape) % 5
        r = transfer.compare(dict.fromkeys(keys, x), x * 0, t, ~t, phases)
        self.assertFalse(r["pass"])
        self.assertEqual(r["vsRemoved"]["gain"], 0)
