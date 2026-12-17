"""Test the conditional update without any GB10 or evaluation data."""

import unittest

import numpy as np
import rtm_trust_balance as study
import rtm_trust_balance_score as score
import torch


class BalanceTests(unittest.TestCase):
    def test_endpoints_and_ties(self):
        z = (
            np.array(
                [
                    [2, 1, 0, 0, 0, 0, 3, 2],
                    [0, 0, 3, 1, 2, 2, 0, 0],
                    [2, 2, 0, 0, 2, 2, 0, 0],
                    [0, 1, 2, 5, 0, 0, 0, 0],
                ],
                float,
            )
            / 8
        )
        x, m = study.encode(np.tile(z / 2, (1, 2)))
        np.testing.assert_array_equal(x[:, :8], x[:, 8:])
        self.assertEqual(study.forecast(m, np.ones(4)), study.forecast(m, np.zeros(4)))

    def test_mass_and_symmetry(self):
        rng = np.random.default_rng(1200)
        z = rng.dirichlet(np.ones(8), 128).reshape(-1, 4, 2)
        s = rng.uniform(-1, 1, len(z))

        def both(v, t):
            _, m = study.encode(np.tile(v.reshape(-1, 8) / 2, (1, 2)))
            return m, study.forecast(m, t)

        m, a = both(z, s)
        _, b = both(z[:, [0, 2, 1, 3]], -s)
        _, c = both(z[:, :, ::-1], s)
        for u, v in (
            (a["tool"], b["tool"]),
            (a["weight"], 1 - np.array(b["weight"])),
            (a["tool"], 1 - np.array(c["tool"])),
        ):
            np.testing.assert_allclose(u, v, atol=1e-12, rtol=0)
        # Explicitly rebuild both live masses by exponential tilting.
        live = z[:, 1:3].copy()
        live[:, 0] *= np.exp(16 * s[:, None])
        z[:, 1:3] = live * (z[:, 1:3].sum((1, 2)) / live.sum((1, 2)))[:, None, None]
        np.testing.assert_allclose(z[:, :, 1].sum(1), a["tool"], rtol=0, atol=1e-12)
        v = torch.zeros(len(z), dtype=torch.float64, requires_grad=True)
        p, _ = study.combine(torch.tensor(m), v)
        p.sum().backward()
        np.testing.assert_allclose(
            v.grad.numpy(), 16 * m[:, 1] * m[:, 2] * (1 - m[:, 2]), atol=1e-12, rtol=0
        )

    def test_oracle(self):
        p = np.array([0.3, 0.5, 0.6, 0.1])
        d = np.array([0.2, -0.6, 0.4, 0])
        r = np.array([0.25, 0.5, 0.75, 0])
        y = np.array([0, 1, 1, 1])
        m = np.stack([p, d, r, [1, 0, 1, 0]], 1)
        result = score.bounds(m, y, np.zeros(4), 0.2)["methods"]
        loss = np.minimum((p - d * r - y) ** 2, (p + d * (1 - r) - y) ** 2)
        self.assertAlmostEqual(result["free"]["brier"], loss.mean())
        self.assertGreater(result["untied"]["brier"], loss.mean())
        self.assertAlmostEqual(result["actual"]["gain"], 0)
