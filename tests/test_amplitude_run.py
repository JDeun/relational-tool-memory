"""Test only the multiplier changes across the two registered interventions."""

import unittest

import rtm_amplitude_run as run
import torch


class Amplitude(unittest.TestCase):
    def test_same_input_larger_amplitude(self):
        g = torch.Generator().manual_seed(5916)
        base = torch.randn(4, 7, 9, generator=g)
        keys = torch.randn(4, 2, 9, generator=g)
        d = torch.randn(17, 9, generator=g)
        idx = torch.tensor([0, 11, 12, 16])
        ids = torch.ones((4, 7), dtype=torch.long)
        active = torch.arange(7)[None, :] < torch.arange(2, 6)[:, None]
        theta = torch.randn(4, 3, generator=g, dtype=torch.float64)
        out = []
        for scale in (0.05, run.SCALE):
            state = torch.full((4, 9), torch.nan)
            z = torch.full((4,), torch.nan, dtype=torch.float64)
            make = run.original.writer(theta, ids[0, :1], z, idx, d, state, scale=scale)
            apply, _ = make(list(range(4)), ids, active)
            h, w = apply(base, keys, torch.zeros(9), active)
            reverse, _ = apply(base, keys.flip(1), torch.zeros(9), active)
            torch.testing.assert_close(h + reverse, base * 2)
            torch.testing.assert_close(h[:, :-1], base[:, :-1], atol=0, rtol=0)
            out.append((h - base, w, state, z))
        self.assertTrue(out[0][0].norm() > 0)
        torch.testing.assert_close(out[0][0] * 4, out[1][0], atol=1e-6, rtol=1e-6)
        for k in (1, 2, 3):
            torch.testing.assert_close(out[0][k], out[1][k], atol=0, rtol=0)
        with self.assertRaises(ValueError):
            run.original.writer(theta, ids[0, :1], z, idx, d, state, scale=0.50)
