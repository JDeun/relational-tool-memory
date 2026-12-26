"""Independent checks for bounded slot corrections and signed confirmation replay."""

import unittest

import numpy as np
import rtm_age_confirm_bound as limits
import torch


class SlotBoundChecks(unittest.TestCase):
    def test_grid(self):
        rng = np.random.default_rng(108401)
        p = rng.dirichlet(np.ones(4), size=64)
        p[:4] = np.eye(4)
        u, w, v, r = p.T
        z = np.stack([u, v, u + w, v + r], axis=1)
        y = rng.integers(0, 2, len(p))
        mask = np.arange(len(p)) % 4 != 3
        for cap in limits.CAPS:
            result = limits.envelope(z, y, mask, cap)
            s = np.linspace(-cap, cap, 257)[:, None] * mask
            prob = p[None, :, :] * np.exp(16 * s[:, :, None] * np.array([0, 0, 1, 1]))
            loss = (prob[:, :, [0, 2]].sum(-1) / prob.sum(-1) - y) ** 2
            for name, x in (
                ("both", loss),
                ("weaken", loss[128:]),
                ("strengthen", loss[:129]),
            ):
                np.testing.assert_allclose(result[name], x.min(0), rtol=0, atol=1e-12)
        with self.assertRaises(AssertionError):
            limits.envelope(z, np.full(len(z), 0.5), mask, 1)

    def test_freeze(self):
        s = limits.score
        with torch.no_grad():
            data = s.b.fresh.read(s.trial.PATH)
            assert set(data["held"]) == {"x"}
            self.assertEqual(s.trial.digest(data), s.INPUTS)
            self.assertEqual(s.trial.digest(s.trial.apply(data)), s.DIRECT)
            self.assertEqual(
                s.trial.digest(s.b.fresh.read(s.trial.FORECASTS)), s.DIRECT
            )

    def test_zero_strength(self):
        z = np.array([[0, 1, 0, 1], [0, 0, 1, 0], [0.2, 0.6, 0.25, 0.75]])
        result = limits.envelope(z, np.array([1, 0, 1]), np.ones(3, bool), 1)
        for v in result.values():
            np.testing.assert_allclose(v, [0, 0, 0.04], rtol=0, atol=1e-12)
