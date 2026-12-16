"""Check reversibility, direct readout rank, and training-label isolation."""

import unittest

import numpy as np
import rtm_pair_write_train as train
import torch


class Write(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(84001)
        self.x = torch.tensor(rng.dirichlet(np.ones(8), size=(32, 2)).reshape(32, 16) / 2, dtype=torch.float32)
        self.m = train.cross.joint_hypothesis_vectors(self.x, torch.zeros(32))
        self.d = self.x[:, 8:] - self.x[:, :8]
        self.w = torch.randn((8, 8), generator=torch.Generator().manual_seed(84001), requires_grad=True)

    def test_correction(self):
        z = train.write.write(self.m, self.d, self.w, False)
        self.assertTrue(torch.equal(z[:, 16:24], z[:, 24:32]))
        torch.testing.assert_close(torch.autograd.grad(z.sum(), self.w)[0], torch.zeros_like(self.w))
        self.assertTrue(torch.equal(self.m, train.write.write(self.m, self.d, self.w * 0, True)))
        expected = train.write.write(self.m, self.d, self.w, True)
        self.assertTrue(torch.equal(expected[:, :24], self.m[:, :24]))
        self.assertTrue(torch.equal(expected[:, 32:], self.m[:, 32:]))

    def test_direct_rank(self):
        col = self.w[:, 1::2].sum(1)
        expected = (2 * (self.x[:, 9::2].sum(-1) + self.d @ col)).clamp(0, 1)
        torch.testing.assert_close(train.direct(self.m, self.d, self.w), expected)
        shifted = col + 2
        torch.testing.assert_close(self.d @ shifted, self.d @ col)
        with self.assertRaises(AssertionError):
            train.labels([{"version": v} for v in (827, 828, 829, 830)], "cpu")
