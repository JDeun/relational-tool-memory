"""R1822. Verify outcome masking, slot locality and training batches."""

import unittest

import numpy as np
import rtm_trust_analog_write as exp
import torch


class Analog(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(182205)
        a = rng.dirichlet(np.ones(8), size=(2, 2, 7))
        q = rng.dirichlet(np.ones(2), size=(2, 7)).transpose(2, 0, 1)
        self.pair = np.concatenate([a, (a * q[..., None]).sum(0, keepdims=True)]), q
        self.y = rng.integers(2, size=14)
        self.dist = rng.random((14, 7))
        self.idx = (np.arange(14)[:, None] + np.arange(7)) % 14

    def assemble(self, y, k):
        return exp.assemble(
            self.pair, exp.episodes(self.pair, y), self.idx, self.dist, k
        )

    def test_mask(self):
        torch.testing.assert_close(
            self.assemble(self.y, "masked"),
            self.assemble(1 - self.y, "masked"),
            atol=0,
            rtol=0,
        )
        a = self.assemble(self.y, "internal")
        b = self.assemble(self.y, "damaged")
        self.assertTrue(torch.equal(a[:, 8:], b[:, 8:]))
        self.assertTrue(((a[:, 2] - b[:, 2]).abs() > 0.99).all())

    def test_locality(self):
        x = self.assemble(self.y, "internal")
        w = exp.initial()
        w[8:16] = torch.eye(8)
        original = exp.writes(x, w, "internal")
        for j in range(7):
            altered = x.clone()
            altered[:, 8 * j : 8 * j + 8] = 0
            expected = original.clone()
            expected[:, :, j] = 0
            self.assertTrue(torch.equal(exp.writes(altered, w, "internal"), expected))
        self.assertTrue(torch.equal(exp.writes(x, w, "internal"), original))

    def test_training(self):
        self.assertEqual(exp.order().shape, (448, 16))
        for v in exp.order().reshape(8, 896):
            self.assertTrue(torch.equal(v.sort().values, torch.arange(896)))
        x = self.assemble(self.y, "internal")
        for k in ("direct", "nonlinear"):
            self.assertEqual(
                exp.score(None, x, exp.initial(), k).abs().max().item(), 0.0
            )
