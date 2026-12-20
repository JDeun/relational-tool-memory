import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from research.runtime.rtm_gemma_cross_read import GemmaCrossRead


class Norm(torch.nn.Module):
    def forward(self, x):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)


class ProbeReader:
    """Compare explicit three-position softmax to a two-position cache."""

    def __init__(self):
        rng = torch.Generator().manual_seed(5575)

        def normal(*shape):
            return torch.randn(*shape, dtype=torch.float64, generator=rng)

        self.gemma, self.heads, self.positions = True, 8, [4, 8]
        self.norm = Norm()
        self.block = SimpleNamespace(
            post_attention_layernorm=Norm(), pre_feedforward_layernorm=Norm()
        )
        self.x = normal(1, 11, 32)
        self.head = normal(4, 32)
        self.scale = 0.25
        self.logits = normal(1, 8, 3)
        self.values = normal(8, 3, 32)
        p = self.logits.softmax(-1)
        self.mass = p[:, :, :2]
        means = (p[0, :, :, None] * self.values).sum(1)
        self.dictionary = (self.values[:, :2] - means[:, None]).flatten(0, 1)
        self.origin = means.sum(0, keepdim=True)
        self.z = normal(5, 8, 2)

    def output(self, h):
        return 2 * (self.norm(h[:, -1]) @ self.head.T / 2).tanh()

    def tail(self, y):
        h = self.block.post_attention_layernorm(y[:, None]) + self.x[:, -1:]
        return self.output(h + self.block.pre_feedforward_layernorm(h).sin())

    def attention(self, z):
        delta = torch.nn.functional.pad(4 * z.tanh(), (0, 1))
        prob = (self.logits + delta).softmax(-1)
        return torch.einsum("nhk,hkd->nd", prob, self.values)

    def full(self, z):
        return self.tail(self.attention(z))

    def cached(self, z):
        a = self.mass * torch.expm1(4 * z.tanh())
        c = a / (1 + a.sum(-1, keepdim=True))
        return self.tail(self.origin + c.flatten(1) @ self.dictionary)


class GemmaCrossReadTest(unittest.TestCase):
    def setUp(self):
        self.reader = ProbeReader()
        self.read = GemmaCrossRead(self.reader)

    def test_full_and_cached(self):
        r = self.reader
        z = r.z.requires_grad_()
        before = r.full(z).detach()
        errors = self.read.audit(z)
        self.assertLess(max(errors.values()), 1e-11)
        self.assertIn("experienceOff", errors)
        self.assertIn("relationOff", errors)
        out = self.read.read(z)
        self.assertEqual(set(out), {"hidden", "preMLP", "coefficients", "write"})
        for x in out.values():
            self.assertEqual(x.shape, (len(z), 16))
            self.assertEqual(x.dtype, torch.float64)
            self.assertFalse(x.requires_grad)
        torch.testing.assert_close(out["write"], z.flatten(1))
        self.assertNotIn("output", vars(r))
        torch.testing.assert_close(before, r.full(z), rtol=0, atol=0)

    def test_projection_and_original_vocabulary(self):
        r, z = self.reader, self.reader.z
        out = self.read.read(z)
        hidden, pre, vocab = 0, 0, 0
        for a, b, sign in ((1, 1, 1), (0, 1, -1), (1, 0, -1), (0, 0, 1)):
            x = z * z.new_tensor([a, b])
            u = r.x[:, -1] + r.block.post_attention_layernorm(r.attention(x))
            h = r.norm(u + r.block.pre_feedforward_layernorm(u).sin())
            hidden = hidden + sign * h
            pre = pre + sign * u
            vocab = vocab + sign * r.full(x)
        torch.testing.assert_close(out["hidden"], hidden @ self.read.basis)
        torch.testing.assert_close(out["preMLP"], pre @ self.read.basis)
        self.assertFalse(out["hidden"].mean(-1).abs().max() < 1e-6)
        self.assertFalse(
            torch.allclose(out["preMLP"], out["coefficients"] @ self.read.projected)
        )
        torch.testing.assert_close(
            self.read.legacy(z), (vocab - vocab.mean(-1, keepdim=True)) / r.scale
        )

    def test_restore_on_error(self):
        r = self.reader
        before = r.full(r.z)
        for method in ("cached", "full"):
            with patch.object(r, method, side_effect=RuntimeError("probe")):
                with self.assertRaisesRegex(RuntimeError, "probe"):
                    self.read.audit(r.z)
            self.assertNotIn("output", vars(r))
            self.assertFalse(r.block.pre_feedforward_layernorm._forward_pre_hooks)
            torch.testing.assert_close(r.full(r.z), before, atol=0, rtol=0)

    def test_input_checks(self):
        r = self.reader
        for x in (r.z.float(), r.z[:0], r.z[:, :7], r.z * torch.nan):
            with self.assertRaises(ValueError):
                self.read.read(x)
        for name, value in (
            ("gemma", False),
            ("positions", [3, 7]),
            ("heads", 16),
            ("mass", torch.zeros_like(r.mass)),
            ("origin", r.origin.float()),
            ("head", r.head[:2]),
        ):
            with patch.object(r, name, value), self.assertRaises(ValueError):
                GemmaCrossRead(r)
