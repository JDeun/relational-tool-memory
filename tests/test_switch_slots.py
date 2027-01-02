import unittest

import numpy as np
import test_switch_qwen
import torch
from switch_episodes import build
from switch_factorial import run
from switch_slots import Centered, Slots


class RoutedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        test_switch_qwen.ReadTests.setUpClass()
        cls.reader = test_switch_qwen.ReadTests.reader
        cls.router = Slots(cls.reader)

    def test_hook(self):
        r = self.router
        q = torch.arange(24) % 8
        z = torch.randn(24, 8)
        torch.testing.assert_close(r.hook(z, q), r.logits(z, q), atol=6e-5, rtol=6e-5)
        torch.testing.assert_close(
            Centered(r).logits(z * 0, q), torch.zeros(24), atol=6e-5, rtol=0
        )
        self.assertEqual(r.basis.shape, (8, 96))

    def test_frozen(self):
        r = self.router
        other = Slots(self.reader, r)
        self.assertIs(other.keys, r.keys)
        self.assertIs(other.basis, r.basis)
        self.assertTrue(torch.equal(other.alpha, r.alpha))

    def test_run(self):
        rng = np.random.default_rng(490701002)
        group = [
            {
                "name": "toy",
                "offset": i,
                "block": rng.integers(97, 104, size=2048, dtype=np.uint8).tobytes(),
            }
            for i in range(64)
        ]
        train = build(rng, group[:48], 24)
        held = build(rng, group[48:], 8)
        result = run(
            (self.reader, self.router, Slots(self.reader, self.router)),
            train,
            held,
            490701003,
        )
        p = result["results"]["inside"]["hook"]
        np.testing.assert_array_equal(p, result["ablation"]["unseen"]["hook"])
        for item in result["ablation"].values():
            np.testing.assert_allclose(
                item["hook"], item["natural"], atol=6e-5, rtol=6e-5
            )
