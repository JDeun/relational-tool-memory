"""Check causal resetting, decay, restoration and normalization."""

import unittest

import numpy as np
import rtm_age_audit_recovery as r
import torch


class RecoveryTests(unittest.TestCase):
    def test_peak(self):
        f = torch.tensor(
            [[0, 0.5, 0.225, 0, 0.9], [0.1, 0, 0.9, 0.05, 0.1]], dtype=torch.float64
        )
        a = r.gates(f)
        for t in range(5):
            h = torch.stack([f[:, s] * (0.9 ** (t - s)) for s in range(t + 1)]).amax(0)
            expected = torch.where(h > 0, a["current"][:, t] * f[:, t] / h, 0.0)
            torch.testing.assert_close(expected, a["peak"][:, t])
            shorter = r.gates(f[:, : t + 1])
            self.assertTrue(torch.equal(shorter["peak"], a["peak"][:, : t + 1]))
        self.assertTrue(torch.equal(a["current"][:, 0], a["peak"][:, 0]))
        self.assertEqual(a["peak"][0, -1], a["current"][0, -1])
        self.assertEqual(a["peak"][0, 2], a["current"][0, 2] / 2)

    def test_counterfactual(self):
        z = torch.arange(1, 1025, dtype=torch.float64).reshape(128, 4, 2)
        q = z / z.sum((1, 2), keepdim=True)
        g = r.factors(q)
        r.rebound(q, g)
        params = {"matrix": [[1, 2, 3], [3, 2, 1]], "scale": 0.5}
        s = np.linspace(-0.5, 0.5, 128)
        p = r.j.apply(q, s, "joint", params)
        np.testing.assert_array_equal(
            p, r.j.apply(q, s, "joint", params, gate=torch.ones_like(g["peak"]))
        )
        disabled = r.j.apply(q, s, "joint", params, gate=torch.zeros_like(g["peak"]))
        np.testing.assert_allclose(
            disabled, q[:, :, 1].sum(1).numpy().reshape(2, 64), rtol=0, atol=1e-15
        )
