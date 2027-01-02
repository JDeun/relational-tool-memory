"""Check branch symmetry, moments, gradients and removal for the sensitivity read."""

import unittest

import numpy as np
import rtm_trust_cause_sensitivity as fit
import torch


class Sensitivity(unittest.TestCase):
    def test_brute(self):
        rng = np.random.default_rng(1761)
        idx = np.arange(-1, 8)[None]
        q = rng.uniform(0.01, 0.99, (1, 9))
        q = np.stack([q, 1 - q])
        mask = rng.integers(0, 256, (1, 256), dtype=np.uint8)
        a = fit.coefficients(idx, q, mask)
        p = torch.tensor(rng.random((2, 9)), requires_grad=True)
        y = torch.tensor(rng.integers(0, 2, 9))
        result = fit.expected(p, y, fit.moments(a))
        manual = torch.zeros_like(result)
        for h, prob in enumerate(fit.early.MASS):
            weights = [1.0]
            for t in range(8):
                bit = fit.early.BITS[h, t]
                r = fit.early.RATES[t][fit.early.PREFIX[h, t]]
                u = q[0, 0, t + 1] * (r if bit else 1 - r)
                v = q[1, 0, t + 1] * (1 - r if bit else r)
                weights.append(1 if mask[0, h] & (1 << t) else u / (u + v))
            w = torch.tensor(weights, dtype=p.dtype)
            manual = manual + prob * (w * p[0] + (1 - w) * p[1] - y).square()
        torch.testing.assert_close(result, manual, rtol=0, atol=1e-12)
        g, h = [torch.autograd.grad(v.sum(), p)[0] for v in (result, manual)]
        torch.testing.assert_close(g, h, rtol=0, atol=1e-12)

    def test_relabel(self):
        rng = np.random.default_rng(1762)
        idx = np.array([[0]])
        q = np.array([0.27, 0.73]).reshape(2, 1, 1)
        zero = np.zeros((1, 256), dtype=np.uint8)
        p = rng.random(2)
        a = fit.coefficients(idx, q, zero)[0, 0, 0]
        b = fit.coefficients(idx, q[::-1], zero)[0, 0, 128]
        self.assertAlmostEqual(p[0] + a * (p[1] - p[0]), p[1] + b * (p[0] - p[1]))
        self.assertFalse(fit.coefficients(idx, q, zero + 1).any())

    def test_equal_views(self):
        rng = np.random.default_rng(1760)
        z = rng.random((2, 8, 4, 2))
        z /= z.sum((-2, -1), keepdims=True)
        x = fit.encode(z, z).reshape(-1, 16)
        w = torch.tensor(rng.normal(size=(2, 8, 8)))
        a = fit.net.base.write(x, w)
        self.assertEqual(float(a[..., 1].abs().max()), 0)
        out = fit.revise(x, fit.net.Reader.score(None, a, "direct"))
        np.testing.assert_allclose(out, z.reshape(-1, 4, 2), atol=1e-14, rtol=0)
