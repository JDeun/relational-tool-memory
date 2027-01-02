"""Edited GDP final reads on small, unregistered inputs."""

import unittest

import torch
from rtm_repair_memodaydory_model import recurrent
from rtm_repair_memodaydory_retro import adjoint, sample
from rtm_repair_memodaydory_retrocheck import verify


class Retro(unittest.TestCase):
    def test_general_heads_and_writes(self):
        rng = torch.Generator().manual_seed(461)
        for dtype in (torch.float64, torch.float32):
            for b, t, h, d, m, n, f in (
                (1, 1, 2, 5, 1, 6, 3),
                (2, 3, 2, 7, 2, 2, 3),
                (1, 9, 1, 3, 4, 4, 2),
            ):

                def draw(*shape, dt=dtype):
                    return torch.randn(*shape, dtype=dt, generator=rng)

                x = (
                    draw(b, t, h, d),
                    draw(b, t, m, h, d),
                    draw(b, t, m, n, f),
                    -draw(b, t, n).abs(),
                    draw(b, t, m, n).sigmoid(),
                )
                before = [a.clone() for a in x]
                y = adjoint(*x)
                self.assertEqual(y.shape, (b, 5, t, n, f))
                verify(x, y)
                for saved, now in zip(before, x, strict=True):
                    self.assertTrue(torch.equal(saved, now))

    def test_one_write_is_affine(self):
        q, k, v, g, beta = sample(53, torch.float64, 5)
        skip, half, reverse, blank, restore = adjoint(
            q, k[:, :, :1], v[:, :, :1], g, beta[:, :, :1]
        ).unbind(1)
        torch.testing.assert_close((skip + restore) / 2, half, rtol=0, atol=1e-12)
        torch.testing.assert_close((reverse + restore) / 2, blank, rtol=0, atol=1e-12)

    def test_zero_gate_retains_decay_and_last_query_only(self):
        q, k, v, g, beta = sample(312, torch.float64, 7)
        beta[:, 1] = 0
        g[:, 1] = -2.0
        y = adjoint(q, k, v, g, beta)
        self.assertTrue(torch.equal(y[:, :, 1], y[:, 4:5, 1].expand_as(y[:, :, 1])))
        altered = g.clone()
        altered[:, 1] = 0
        self.assertGreater(
            float((adjoint(q, k, v, altered, beta) - y).abs().max()), 1e-3
        )
        q[:, :-1] = 10.0
        self.assertTrue(torch.equal(adjoint(q, k, v, g, beta), y))

    def test_earlier_edits_can_be_completely_erased(self):
        q, k, v, g, beta = sample(515, torch.float64, 5)
        g[:, 3] = -1000
        y = adjoint(q, k, v, g, beta)
        self.assertTrue(torch.equal(y[:, :, :3], y[:, 4:5, :3].expand_as(y[:, :, :3])))
        verify((q, k, v, g, beta), y)

    def test_half_gate_and_restored_read_on_correlated_keys(self):
        q, k, v, g, beta = sample(516, torch.float64, 5)
        k = k[:, :, :1].expand_as(k)
        beta.fill_(1)
        y = adjoint(q, k, v, g, beta)
        self.assertGreater(float((y[:, 1] - (y[:, 0] + y[:, 4]) / 2).abs().max()), 1e-3)
        torch.testing.assert_close(
            y[:, 4],
            recurrent(q, k, v, g, beta)[:, -1:].expand_as(y[:, 4]),
            rtol=0,
            atol=1e-12,
        )
        verify((q, k, v, g, beta), y)

    def test_reject_invalid_shapes_gates_and_nonfinite_values(self):
        q, k, v, g, beta = sample(11, torch.float32, 3)
        for args in (
            (q, k, v, g, beta + 1),
            (q, k, v, -g, beta),
            (q, k, v[:, :1], g, beta),
            (q, k, v, g, beta.double()),
            (q, k, v[:, :, :, :3], g[:, :, :3], beta[:, :, :, :3]),
            (q, k * torch.nan, v, g, beta),
        ):
            with self.assertRaises(ValueError):
                adjoint(*args)
