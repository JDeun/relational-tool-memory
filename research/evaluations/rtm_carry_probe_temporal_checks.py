"""R1880/R1882. Bound, causality, delivery symmetry and memory removal."""

import unittest

import numpy as np
import rtm_carry_probe_relative_bound as limits
import rtm_carry_probe_temporal as study
import torch


class TemporalTests(unittest.TestCase):
    def test_mixed_bound(self):
        rng = np.random.default_rng(188001)
        p, q, b = rng.random((3, 2, 25))
        q[:, 0] = p[:, 0]
        y = rng.integers(0, 2, 25)
        common, free, _ = limits.bounds(p, q, b, y)
        grid = np.linspace(0.0, 1.0, 1001)[:, None, None]
        risk = (p + grid * (q - p) - y) ** 2
        brute = limits.average((b - y) ** 2) - (
            0.9 * risk[:, 0] + 0.1 * risk[:, 1]
        ).min(0)
        np.testing.assert_allclose(common, brute, atol=2.51e-7, rtol=0)
        np.testing.assert_allclose(
            free, limits.average((b - y) ** 2 - risk.min(0)), atol=1e-12, rtol=0
        )

    def test_prefix(self):
        rng = np.random.default_rng(188201)
        a = rng.dirichlet(np.ones(6), size=(2, 1, 8)).reshape(2, 1, 8, 3, 2)
        u = rng.uniform(0.1, 0.9, size=(2, 1, 8))
        u[1] = 1 - u[0]
        m = (a * u[..., None, None]).sum(0)
        lag = np.array([[-1, 0, 1, 2, 0, 1, 2, 3]])
        x, b = study.encode(a, m, u, lag)
        self.assertEqual(x.shape, (2, 5, 2, 8))
        torch.testing.assert_close(x[:, 0, 0], x[:, 1, 0])
        torch.testing.assert_close(x[:, 2, 0], x[:, 4, 0])
        v, c = study.encode(a[::-1].copy(), m, u[::-1].copy(), lag)
        torch.testing.assert_close(v.flip(0), x)
        torch.testing.assert_close(c.flip(0), b)
        a[:, :, 4:] = a[::-1, :, 4:].copy()
        u[:, :, 4:] = u[::-1, :, 4:].copy()
        v, c = study.encode(a, m, u, lag)
        torch.testing.assert_close(v[:, :2], x[:, :2])
        torch.testing.assert_close(c[:, :2], b[:, :2])
        torch.testing.assert_close(
            study.predict(b, b.new_zeros(2, 5, 4)), b[..., 1].sum(-1)
        )
