"""Evidence-only writes and the zero-correction reference for R1041."""

import unittest

import numpy as np
import rtm_age_direct as direct
import rtm_age_internal as internal
import torch

fit = direct.fit


class AgeWriteChecks(unittest.TestCase):
    def test_evidence_replacement(self):
        rng = np.random.default_rng(103901)
        z = rng.dirichlet(np.ones(8), size=(3, 64)).reshape(3, 64, 4, 2)
        z[:, 0, 0] = z[:, 0].sum(-2)
        z[:, 0, 1:] = 0
        f = np.arange(64) / 100
        x = direct.data.encode(z, f)
        m, d, _ = fit.inputs(x, "cpu")
        self.assertEqual(m.shape[0], 192)
        self.assertFalse(d[::64].any())
        a, c = np.moveaxis(2 * x.reshape(3, 64, 2, 8), 2, 0)
        np.testing.assert_allclose(
            a[..., 2:].sum(-1), np.broadcast_to(f, (3, 64)), rtol=0, atol=1e-12
        )
        np.testing.assert_array_equal(c, z.reshape(3, 64, 8))
        q = fit.masses(torch.from_numpy(x))
        p = fit.combine(q, torch.zeros(len(q), dtype=q.dtype))
        np.testing.assert_allclose(
            p.numpy(), z[..., 1].sum(-1).ravel(), rtol=0, atol=1e-12
        )

    def test_direction_and_saturation(self):
        states = torch.tensor(
            [[0.2, 0.3, 0.5, 0.5], [0.7, 0.0, 1.0, 0.0], [0.0, 0.9, 0.0, 1.0]],
            dtype=torch.float64,
        )
        s = torch.zeros(3, dtype=torch.float64, requires_grad=True)
        fit.combine(states, s).sum().backward()
        torch.testing.assert_close(
            s.grad, torch.tensor([0.8, 0.0, 0.0], dtype=torch.float64)
        )
        for value in (-1.0, 1.0):
            pred = fit.combine(states, torch.full_like(s, value))
            self.assertTrue(torch.all((0 <= pred) & (pred <= 1)))
            torch.testing.assert_close(
                pred[1:], torch.tensor([0.7, 0.9], dtype=torch.float64)
            )

    def test_same_code_input(self):
        self.assertEqual(internal.train.DIGEST, direct.SOURCE)
        self.assertIs(internal.train.fit, fit)
