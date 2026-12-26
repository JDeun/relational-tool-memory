"""Analytic and numerical invariants for mandatory stopping."""

import unittest

import rtm_carry_online_current_deadline_fit as run
import torch


class Mandatory(unittest.TestCase):
    def test_recurrence(self):
        gen = torch.Generator().manual_seed(228801)
        z, r = [
            torch.randn((9, 8), generator=gen, dtype=torch.float64, requires_grad=True)
            for _ in range(2)
        ]
        value = run.expected(z, r)
        ref = run.backward(z, r)
        torch.testing.assert_close(value, ref, atol=1e-13, rtol=0)
        dz, dr = torch.autograd.grad(value.sum(), (z, r))
        a, b = torch.autograd.grad(ref.sum(), (z, r))
        torch.testing.assert_close(dz, a, atol=1e-13, rtol=0)
        torch.testing.assert_close(dr, b, atol=1e-13, rtol=0)
        self.assertFalse(dz[:, 3:].any() or dr[:, 4:].any())
        torch.testing.assert_close(dr.sum(-1), torch.ones_like(value))
        self.assertTrue(torch.autograd.gradcheck(run.expected, (z, r)))

    def test_common_shift(self):
        z = torch.linspace(-2, 2, 8, dtype=torch.double, requires_grad=True)
        r = z.detach() ** 2
        value = run.expected(z, r)
        after = run.expected(z, r + 5)
        torch.testing.assert_close(value + 5, after)
        torch.testing.assert_close(
            torch.autograd.grad(value, z)[0], torch.autograd.grad(after, z)[0]
        )

    def test_half_hazards(self):
        r = torch.eye(8)
        value = run.expected(torch.zeros_like(r), r)
        torch.testing.assert_close(
            value, torch.tensor([0.5, 0.25, 0.125, 0.125, 0, 0, 0, 0])
        )
        with self.assertRaises(ValueError):
            run.expected(torch.zeros(7), torch.ones(7))
