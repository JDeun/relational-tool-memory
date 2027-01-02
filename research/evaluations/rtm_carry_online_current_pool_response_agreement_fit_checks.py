"""Unit tests for bounded agreement adjustments, head isolation and held-out data."""

import unittest

import numpy as np
import rtm_carry_online_current_pool_response_agreement_fit as fit
import torch


class AgreementHead(unittest.TestCase):
    def test_range(self):
        rng = np.random.default_rng(2938)
        u = np.concatenate([[0.0, 1.0], rng.uniform(size=1000)])
        for t in (-1.0, -0.6, 0.0, 0.7, 1.0):
            a = u + u * (1 - u) * t
            self.assertGreaterEqual(a.min(), 0)
            self.assertLessEqual(a.max(), 1)
            np.testing.assert_array_equal(a[:2], u[:2])

    def test_head(self):
        g = torch.Generator().manual_seed(2938)
        x = torch.randn(3, 2, 7, 20, generator=g, dtype=torch.float64)
        z = torch.randn(3, 2, 5, 4, generator=g, dtype=torch.float64)
        w = torch.randn(5, 4, 20, generator=g, dtype=torch.float64, requires_grad=True)
        v = fit.adjust(x, z, w)
        for m in range(5):
            expected = ((z[:, :, m] @ w[m]).unsqueeze(-2) * x).sum(-1).tanh()
            torch.testing.assert_close(v[:, :, m], expected)
        v[:, :, 2].sum().backward()
        self.assertEqual(w.grad[[0, 1, 3, 4]].abs().max().item(), 0)
        self.assertGreater(w.grad[2].abs().max().item(), 0)
        self.assertEqual(fit.adjust(x, z * 0, w).abs().max().item(), 0)

    def test_fold(self):
        g = np.random.default_rng(2938)
        rows = []
        for _ in range(4):
            parts = tuple(
                g.standard_normal((256, 1, 9, *shape))
                for shape in ((2, 20), (6, 4), (2,), (2,))
            )
            rows.append((parts, None))
        a, meta = fit.train([None, *rows], 0)
        b, _ = fit.train([*rows, None], 4)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(meta["trained"], list(fit.TRIALS[1:]))


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
