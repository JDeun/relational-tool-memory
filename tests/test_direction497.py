import unittest
from types import SimpleNamespace

import torch
from rtm_direction497 import margin, read_one, tangent, train, vector


class MemoryTest(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(24)
        self.x = torch.randn(6, 13, generator=g)
        self.d = (
            SimpleNamespace(
                mlp=torch.nn.SiLU(), post_attention_layernorm=torch.nn.Identity()
            ),
            torch.randn(5, 13, generator=g),
            torch.ones(13),
        )

    def test_equation(self):
        g = torch.eye(4)
        y = torch.ones(4, 4)
        self.assertTrue(torch.allclose(vector(g, torch.zeros(4), y), 2 * y / 1.01))

    def test_local_linearization(self):
        m, g = tangent(self.x, self.d)
        delta = self.x.roll(3, 1) * 0.001
        actual = margin(self.x + delta, self.d)
        self.assertTrue(torch.allclose(m + (g * delta).sum(1), actual, atol=5e-5))

    def test_one_at_a_time(self):
        texts = ["abc", "def", "ghi", "jkl"]
        fit = train(self.x[:4], texts, torch.eye(4) * 2 - 1, self.d)
        old = fit["v"].clone()
        a = read_one(self.x[4], "abg", fit, self.d)
        read_one(self.x[5], "bgh", fit, self.d)
        self.assertEqual(a, read_one(self.x[4], "abg", fit, self.d))
        self.assertEqual(a["inverse"], a["internal"][::-1])
        self.assertEqual(len(set(a["mean"])), 1)
        self.assertTrue(torch.equal(old, fit["v"]))
