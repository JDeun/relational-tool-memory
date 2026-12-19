"""R1842. Verify the auxiliary objective without access to held stage labels."""

import unittest

import numpy as np
import rtm_trust_analog_supervise as fit
import rtm_trust_analog_write_checks as example
import torch


class Supervised(unittest.TestCase):
    def test_objective(self):
        d = example.Analog()
        d.setUp()
        stage = torch.arange(14) % 4
        s = torch.randn(
            (14, 4),
            dtype=torch.float64,
            generator=torch.Generator().manual_seed(184201),
            requires_grad=True,
        )
        y = torch.from_numpy(d.y).double()
        context = fit.tilt.context(d.pair)
        obj = fit.objective(context, s, y, stage)
        self.assertEqual(obj.shape, (3, 2, 14))
        for i, e in enumerate(fit.mem.proj.RATES):
            w = fit.tilt.factors(s).detach().numpy()
            raw = fit.tilt.causes.joint(d.pair, e)[0]
            c = fit.tilt.causes.tilt(raw, w)[0].sum(-1)
            p = fit.tilt.causes.verify(d.pair, e, w)[0]
            cost = (p - d.y) ** 2 + 0.25 * ((c - np.eye(4)[stage.numpy()]) ** 2).sum(-1)
            np.testing.assert_allclose(
                obj[i].detach().numpy(), cost, atol=1e-12, rtol=0
            )
        obj.sum().backward()
        self.assertTrue(s.grad.isfinite().all())

    def test_exact_label(self):
        z = torch.zeros(3, 2, 4, 4, 2, dtype=torch.float64)
        stage = torch.arange(4)
        z[:, :, stage, stage, 1] = 1.0
        s = torch.zeros((4, 4), dtype=z.dtype)
        success = torch.ones(4, dtype=z.dtype)
        self.assertEqual(fit.objective(z, s, success, stage).max(), 0)
        self.assertEqual(fit.objective(z, s, success, stage.roll(1)).min(), 0.5)
