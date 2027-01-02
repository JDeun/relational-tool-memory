"""Small independent checks for R1671–1674."""

import itertools
import unittest

import numpy as np
import rtm_trust_cause_attention_bound as bounds
import rtm_trust_cause_interaction as net
import torch


class InteractionChecks(unittest.TestCase):
    def test_extrema(self):
        p, q = np.array([0.23, 0.88, 0.3]), np.array([0.6, 0.35, 0.3])

        def expand(v):
            return np.stack([1 - v, v], axis=1)[:, None, :]

        result = bounds.bound(expand(p), expand(q))
        v = [
            np.mean((q - y) ** 2 - (p - y) ** 2)
            for y in itertools.product((0, 1), repeat=3)
        ]
        self.assertAlmostEqual(result["upper"], max(v))
        self.assertAlmostEqual(result["lower"], min(v))
        self.assertTrue(bounds.bound(expand(p), expand(p))["excluded"])

    def test_two_writes(self):
        g = torch.Generator().manual_seed(167202)
        z = torch.randn((12, 8, 2), dtype=torch.float64, generator=g)
        h = torch.randn((4, 8, 8), dtype=z.dtype, generator=g)

        def fn(v):
            e, d = v.unbind(-1)
            return net.quadratic(v, h) + e[:, :4].sin() + d[:, 4:].exp() + 3

        jac, scale = net.mixed_jacobian(fn)
        torch.testing.assert_close(jac, h - h.mean(0), rtol=0, atol=1e-12)
        self.assertAlmostEqual(scale, float(jac.norm()) / 2)
        torch.testing.assert_close(
            net.joint(fn(net.corners(z))), net.quadratic(z, jac), rtol=0, atol=1e-12
        )
        for ablate in ([1, 0], [0, 1]):
            value = net.joint(fn(net.corners(z * z.new_tensor(ablate))))
            torch.testing.assert_close(
                value, torch.zeros_like(value), atol=1e-12, rtol=0
            )

    def test_first_gradient(self):
        w = net.initial().requires_grad_()
        z = net.base.write(torch.eye(16, dtype=w.dtype), w)
        torch.testing.assert_close(z[..., 1], torch.zeros_like(z[..., 1]))
        (z[..., 0] * z[..., 1]).sum().backward()
        self.assertEqual(float(w.grad[0].norm()), 0)
        self.assertGreater(float(w.grad[1].norm()), 0)
