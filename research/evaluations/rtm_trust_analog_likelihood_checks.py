"""R1849. Verify the odds update without the latent reply ordering."""

import unittest

import numpy as np
import rtm_trust_analog_likelihood as fit
import rtm_trust_analog_write_checks as fixture
import torch


class Likelihood(unittest.TestCase):
    def setUp(self):
        self.d = fixture.Analog()
        self.d.setUp()
        self.ctx = fit.context(self.d.pair)
        self.s = torch.randn(
            (14, 4),
            dtype=torch.float64,
            generator=torch.Generator().manual_seed(184901),
        )

    def test_symmetry(self):
        z, q = self.d.pair
        rev = fit.context((z[[1, 0, 2]], q[::-1]))
        mass = fit.calibrated(self.ctx, self.s)
        torch.testing.assert_close(mass.flip(0), fit.calibrated(rev, self.s))
        torch.testing.assert_close(mass.sum(0), self.ctx[0].sum(0))
        torch.testing.assert_close(fit.calibrated(self.ctx, self.s * 0), self.ctx[0])
        for e in fit.mem.proj.RATES:
            expected = fit.tilt.causes.joint(self.d.pair, e)[0]
            np.testing.assert_allclose(
                fit.posterior(self.ctx[0], e).numpy(), expected, atol=1e-12
            )

    def test_no_information(self):
        a = np.eye(8)[np.arange(14) % 8]
        ctx = fit.context((np.stack([a] * 3), np.full((2, 14), 0.5)))
        v = fit.calibrated(ctx, self.s.requires_grad_())
        torch.testing.assert_close(v, ctx[0])
        v.sum().backward()
        self.assertTrue(self.s.grad.isfinite().all())

    def test_gradient(self):
        y = torch.from_numpy(self.d.y).double()
        stage = torch.arange(14) % 4

        def obj(s):
            return fit.objective(self.ctx, s, y, stage)

        costs = obj(self.s)
        self.assertEqual(costs.shape, (3, 2, 14))
        self.assertTrue(
            torch.autograd.gradcheck(obj, (self.s.requires_grad_(),), fast_mode=True)
        )
        torch.testing.assert_close(
            obj(self.s * 0),
            fit.aux.objective(fit.tilt.context(self.d.pair), self.s * 0, y, stage),
        )
