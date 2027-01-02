"""Synthetic single-token and MLP checks, without accessing any model."""

import math
import unittest
from types import SimpleNamespace

import numpy as np
import torch
from crew_gemma import _attention, _Finish, _ids
from torch.nn import functional as F


class GemmaBridgeTest(unittest.TestCase):
    def test_exact_lookup(self):
        tokens = SimpleNamespace(
            data=[1, 0, 2],
            parts=[np.frombuffer(s, dtype=np.uint8) for s in (b"A", b"B", b"\xff")],
        )
        self.assertEqual(_ids(tokens, ["A", "B", "A"]), [1, 0, 1])
        for seq in ([], [""], ["AB"], [" A"]):
            with self.assertRaises(ValueError):
                _ids(tokens, seq)
        tokens.data.append(0)
        with self.assertRaises(ValueError):
            _ids(tokens, ["A"])

    def test_attention_equivalence(self):
        x = torch.arange(12, dtype=torch.float32).reshape(2, 6) / 10
        scale = torch.tensor([1.0, -1.0, 0.5, 2.0, 1.0, 1.0])
        v = torch.eye(6)[2:4]
        out = torch.eye(6).roll(1, 0)
        actual = _attention(x, scale, v, out, scale, 1e-6)

        def rms(z):
            return scale * z / (z.square().mean(dim=-1, keepdim=True) + 1e-6).sqrt()

        q = x.reshape(2, 3, 1, 2)
        key = q.flip(-1)
        val = (rms(x) @ v.T)[:, None, None, :].expand_as(q)
        full = F.scaled_dot_product_attention(q, key, val).flatten(1)
        torch.testing.assert_close(actual, x + rms(full @ out.T))
        torch.testing.assert_close(
            actual[0], _attention(x[0], scale, v, out, scale, 1e-6)
        )

    def test_mlp_formula_and_input_gradient(self):
        eye = torch.eye(3)
        finish = _Finish(torch.ones(3), eye, 2 * eye, eye, torch.ones(3) * 0.4, 1e-6)
        x = torch.tensor([[[-2.0, 0.3, 1.0]]], requires_grad=True)
        z = x / (x.square().mean() + 1e-6).sqrt()
        y = z.square() * (
            1 + torch.tanh(math.sqrt(2 / math.pi) * (z + 0.044715 * z**3))
        )
        expected = x + 0.4 * y / (y.square().mean() + 1e-6).sqrt()
        actual = finish(x)
        torch.testing.assert_close(actual, expected)
        actual.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertTrue(x.grad.abs().sum() > 0)
