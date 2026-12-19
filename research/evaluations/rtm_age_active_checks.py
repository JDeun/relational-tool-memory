"""R1054–56. Check time alignment, conditional invariants and training gradients."""

import unittest

import numpy as np
import rtm_age_active_fit as fit
import rtm_age_active_inputs as data
import torch


class LiveTests(unittest.TestCase):
    def test_onset_and_return_edges(self):
        h = np.zeros((2, 9))
        h[0, 1] = 1
        h[1, 2] = 1
        np.testing.assert_array_equal(data.clock(h), [0, 0, 1, 1, 1, 0, 0, 0, 0])
        h[0, :] = 0.14
        h[1, :] = 0.17
        expected = [
            sum(0.86 ** (i - 1) * 0.14 * 0.83 ** (t - i) for i in range(1, t + 1))
            for t in range(9)
        ]
        np.testing.assert_allclose(data.clock(h), expected, atol=1e-14, rtol=0)

    def test_preserve_within_group(self):
        z = np.random.default_rng(105401).random((3, 64, 4, 2))
        z[:, 0, 1:3] = 0
        z /= z.sum((2, 3), keepdims=True)
        raw = np.concatenate((z, z), 2).reshape(3, 64, 16) / 2
        prior = np.linspace(0, 0.8, 64)
        x = data.encode(raw, prior)
        np.testing.assert_array_equal(x[..., 8:], raw[..., 8:])
        left = 2 * x[..., :8].reshape(3, 64, 4, 2)
        for group in ([0, 3], [1, 2]):
            a, b = left[:, :, group], z[:, :, group]
            np.testing.assert_allclose(
                a * b.sum((2, 3), keepdims=True),
                b * a.sum((2, 3), keepdims=True),
                rtol=0,
                atol=1e-15,
            )
        np.testing.assert_allclose(
            left[:, :, 1:3].sum((2, 3)), np.tile(prior, (3, 1)), atol=1e-14, rtol=0
        )

    def test_active_odds_derivative_and_zero_control(self):
        z = torch.tensor(
            [[0.2, 0.05, 0.7, 0.3], [0.42, 0.0, 1.0, 0.0], [0.0, 0.93, 0.0, 1.0]],
            dtype=torch.float64,
        )
        s = torch.zeros(3, dtype=torch.float64, requires_grad=True)
        a = fit.combine(fit.classify(z), s)
        p = fit.combine(z, s)
        torch.testing.assert_close(p, z[:, 0] + z[:, 1])
        torch.testing.assert_close(a, z[:, 3])
        da = torch.autograd.grad(a.sum(), s)[0]
        dp = torch.autograd.grad(p.sum(), s)[0]
        torch.testing.assert_close(da, 16 * z[:, 2] * z[:, 3])
        torch.testing.assert_close(dp, 16 * (z[:, 1] * z[:, 2] - z[:, 0] * z[:, 3]))
