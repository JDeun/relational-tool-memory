"""R1370–73. Exact polynomial and causality checks for the new read."""

import unittest

import numpy as np
import rtm_trust_local_interaction as study
import torch


class InteractionChecks(unittest.TestCase):
    def test_hessian(self):
        rng = torch.Generator().manual_seed(137001)
        q, _ = torch.linalg.qr(torch.randn(18, 18, dtype=torch.double, generator=rng))
        h = q @ torch.linspace(-2.0, 2.0, 18, dtype=torch.double).diag() @ q.T
        u, d, info = study.directions(h)
        self.assertLess(info["gap"], 1e-6)
        x = torch.randn((13, 8), generator=rng)
        w = torch.randn((8, 8), generator=rng)
        offset = torch.randn(18, dtype=torch.double, generator=rng)

        def logit(a):
            z = a.double() + offset
            return 0.5 * ((z @ h) * z).sum(-1)

        y = study.contrast(logit, x @ u, (x @ w * d) @ u)
        approx = study.fit.direct("bilinear", x, w)
        torch.testing.assert_close(y, approx.double(), atol=3e-6, rtol=1e-6)
        with self.assertRaises(AssertionError):
            study.directions(torch.eye(9))

    def test_cancellation(self):
        rng = torch.Generator().manual_seed(137002)
        a, b = torch.randn(2, 50, 8, generator=rng, dtype=torch.double)
        y = study.contrast(lambda z: z.sum(-1) + 5.0, a, b)
        self.assertLess(y.abs().max(), 1e-12)
        z = torch.zeros_like(b)
        for c, w in ((a, z), (z, b)):
            val = study.contrast(lambda x: x.sin().sum(-1), c, w)
            torch.testing.assert_close(val, torch.zeros_like(val), atol=0, rtol=0)

    def test_guard(self):
        y = np.ones((4, 32, 64))
        flags = np.tile(np.arange(32) % 2 == 0, (4, 1))
        phase = np.resize(np.arange(5), y.shape)
        arms = {
            "posterior": y * 0.25,
            "force": y * 0.4,
            "ignore": y * 0.35,
            "interaction": y,
        }
        counts = np.full((2, 128), 1 / 128)

        def grade():
            return study.prior.evaluate(arms, y, phase, flags, counts, "interaction")

        self.assertTrue(grade()["pass"])
        arms["close"] = y * 0.99
        self.assertFalse(grade()["pass"])
