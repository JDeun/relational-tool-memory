"""Validate posterior correction, exact zero signal and identical compute path."""

import unittest
from unittest.mock import Mock

import rtm_carry_delivery_reliability_policy as model
import torch


class ReliabilityPolicyTests(unittest.TestCase):
    def test_closed_form(self):
        rng = torch.Generator().manual_seed(2015)
        state = torch.rand((256, 3), generator=rng, dtype=torch.float64)
        z, a, b = state.unbind(-1)
        keep = (1 - z) * a + z * b
        s = torch.linspace(-15, 15, len(keep), dtype=keep.dtype, requires_grad=True)
        out = model.apply_score(state, s, keep)
        ref = a + torch.sigmoid(torch.logit(z) + s.tanh()) * (b - a)
        torch.testing.assert_close(out, ref, rtol=0, atol=4e-16)
        off = torch.zeros_like(s, requires_grad=True)
        v = model.apply_score(state, off, keep)
        self.assertTrue(torch.equal(v, keep))
        torch.testing.assert_close(
            torch.autograd.grad(v.sum(), off)[0],
            z * (1 - z) * (b - a),
            rtol=0,
            atol=2e-16,
        )
        self.assertTrue(torch.all((out >= 0) & (out <= 1)))

    def test_ablation(self):
        reader = Mock()
        reader.score.return_value = torch.zeros(15, 4)
        x = torch.ones(15, 2, 8)
        w = torch.ones(2, 8, 8)
        model.read(reader, x, "internal", w)
        model.read(reader, x, "relationOff", w)
        self.assertEqual(reader.score.call_count, 2)
        (s, k), (v, j) = [c.args for c in reader.score.call_args_list]
        self.assertEqual(k, j)
        self.assertEqual(k, "internal")
        self.assertTrue(torch.equal(s[..., 0], v[..., 0]))
        self.assertTrue(s[..., 1].any())
        self.assertFalse(v[..., 1].any())
