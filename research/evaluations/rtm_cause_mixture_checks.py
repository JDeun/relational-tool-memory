"""Counterfactual and invariance tests for R909–912."""

import unittest

import numpy as np
import rtm_cause_mixture_internal as internal
import torch

direct = internal.direct
fit = direct.fit
geometry = direct.source.diagnostic


class CauseUpdate(unittest.TestCase):
    def test_balanced_schedule(self):
        steps = direct.source.indices().reshape(2, -1)
        np.testing.assert_array_equal(steps, direct.source.indices().reshape(2, -1))
        for rows in steps:
            self.assertEqual(len(set(rows)), 1024)
            np.testing.assert_array_equal(np.bincount(rows // 64), [8] * 128)

    def test_rejected_record_cannot_reenter(self):
        rng = np.random.default_rng(21)
        mass = rng.dirichlet(np.ones(6), (2, 64, 2)).reshape(2, 64, 2, 3, 2)
        t = np.array([True, False])
        checked = direct.source.select(mass, t)
        mass[0, :, 0] = mass[0, :, 0, ::-1].copy()
        mass[1, :, 1] = mass[1, :, 1, ::-1].copy()
        np.testing.assert_array_equal(checked, direct.source.select(mass, t))

    def test_projection_directions(self):
        start = np.array([0.1, 0.9, 0.4, 0.6])
        end = np.array([0.7, 0.3, 0.4, 0.1])
        target = np.array([0.05, 0.2, 0.7, 0.4])
        p, g = geometry.project(start, end, target)
        np.testing.assert_array_equal(p, [0.1, 0.3, 0.4, 0.4])
        for name, i in (
            ("pastInclusion", 0),
            ("pastExclusion", 1),
            ("indistinguishable", 2),
            ("within", 3),
        ):
            self.assertTrue(g[name][i] and g[name].sum() == 1)

    def test_zero_mass_and_shift(self):
        x = torch.tensor([[[0.2, 0.1], [0.3, 0.4], [0.0, 0.0]]], dtype=torch.float64)
        z = torch.tensor([[0.0, 0.0, 5.0]], dtype=torch.float64)
        p = fit.mixture(x, z)
        self.assertAlmostEqual(float(p), 0.5)
        torch.testing.assert_close(p, fit.mixture(x, z + 33))
        self.assertAlmostEqual(float(direct.forecast(x.numpy(), z.numpy())[0]), 0.5)

    def test_paired_read_cyclic_invariance_and_derivative(self):
        gen = torch.Generator().manual_seed(31)
        x = torch.rand(32, 3, 2, generator=gen)
        x /= x.sum((1, 2), keepdim=True)
        prev = x.roll(1, 0)
        w = torch.zeros(8, 8, requires_grad=True)
        fixed = torch.randn(64, generator=gen)

        def read(m, d, a):
            def odds(matrix):
                return (fit.train.write.write(m, d, matrix, True) @ fixed).tanh()

            return odds(a) - odds(torch.zeros_like(a))

        p, z = fit.predict(read, prev, x, w)
        self.assertFalse(z.any())
        p.sum().backward()
        self.assertGreater(float(w.grad.norm()), 0.0)
        w = w.grad.detach()
        p, z = fit.predict(read, prev, x, w)
        alt, other = fit.predict(read, prev.roll(1, 1), x.roll(1, 1), w)
        torch.testing.assert_close(z.roll(1, 1), other)
        torch.testing.assert_close(p, alt)
        self.assertFalse(fit.predict(read, x, x, w)[1].any())

    def test_privileged_phase_is_scoring_only(self):
        rng = np.random.default_rng(4)
        x = rng.dirichlet(np.ones(6), (2, 64, 2)).reshape(2, 64, 2, 3, 2)
        t = np.array([True, False])

        def estimate(i):
            return geometry.diagnostic.estimates(x, t, np.full((2, 64), i))[0]

        stable, change = estimate(0), estimate(1)
        for k in ("verified", "half", "rule", "inspection", "either"):
            np.testing.assert_array_equal(stable[k], change[k])
        self.assertGreater(
            np.abs(stable["knownCause"] - change["knownCause"]).max(), 0.0
        )
