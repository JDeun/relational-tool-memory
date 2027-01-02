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

    def test_anchor_identity_and_gradient(self):
        ref = torch.tensor([0.2, 0.6, 0.5])
        base = torch.tensor([0.1, 0.7, 0.99])
        pred = ref.clone().requires_grad_()
        out = train.combine(base, pred, ref)
        self.assertTrue(torch.equal(out, base))
        torch.testing.assert_close(torch.autograd.grad(out.sum(), pred)[0], torch.ones_like(pred))
        torch.testing.assert_close(
            train.combine(base, torch.tensor([0.0, 0.6, 0.9]), ref), torch.tensor([0.0, 0.7, 1.0])
        )

    def test_bilinear_no_update(self):
        import rtm_pair_bilinear as bilinear

        got = bilinear.direct(self.m, torch.zeros_like(self.d), self.w)
        torch.testing.assert_close(got, 2 * self.x[:, 9::2].sum(-1))
        torch.testing.assert_close(torch.autograd.grad(got.sum(), self.w)[0], torch.zeros_like(self.w))

    def test_origin_bit(self):
        import rtm_pair_anchored as anchored

        rows = np.zeros((2, 8, 16))
        rows[0, :, 8] = 0.5
        rows[1, :, 14] = 0.5
        np.testing.assert_array_equal(anchored.origins([{"x": rows}]), np.repeat([False, True], 8))
        rows[0, 3, 10] = 0.25
        with self.assertRaises(AssertionError):
            anchored.origins([{"x": rows}])

    def test_signal_symmetry(self):
        import rtm_pair_signal as signal

        r = np.array([0.05, 0.4, 0.9])
        for rate in signal.RATES:
            plus = signal.weight(r, True, rate)
            minus = signal.weight(r, False, rate)
            p = r * (1 - rate) + (1 - r) * rate
            np.testing.assert_allclose(plus * p + minus * (1 - p), r)
            np.testing.assert_allclose(plus, 1 - signal.weight(1 - r, False, rate))
        np.testing.assert_equal(signal.weight(r, True, 0.5), r)
        self.assertAlmostEqual(signal.threshold(np.array([0.3]), np.array([0.2]), np.array([0.6])), 0.25)
