"""R1854. Check training labels, orientation and regularization."""

import unittest

import numpy as np
import rtm_trust_analog_benefit as fit
import rtm_trust_analog_write_checks as fixture
import torch


class Benefit(unittest.TestCase):
    def test_received(self):
        d = fixture.Analog()
        d.setUp()
        _, p, _, hit = fit.run.inputs(d.pair, d.pair, d.y, d.idx, d.dist)
        s = torch.randn(
            (2, 8, 14, 4),
            dtype=torch.float64,
            generator=torch.Generator().manual_seed(185401),
        )
        ctx = fit.fit.context(d.pair)
        mass = fit.fit.calibrated(ctx, s).numpy()
        for e in (0.01, 0.1, 0.25):
            v = fit.cases(mass, p, e)
            x, t = fit.labels(v, hit, d.y)
            swapped = fit.cases(mass[:, :, ::-1], p, e)
            np.testing.assert_array_equal(x, np.stack([a[0] for a in swapped])[::-1])
            np.testing.assert_array_equal(x, fit.labels(v, ~hit, 1 - d.y)[0])
            orig = fit.prior.policy(mass, p, hit, e)
            ref = (orig["current"] - d.y) ** 2 - (orig["history"] - d.y) ** 2
            np.testing.assert_allclose(t, ref, atol=1e-12, rtol=0)

    def test_ridge(self):
        rng = np.random.default_rng(185402)
        x = rng.normal(size=(120, 11))
        x[:, 5] = 0
        w = rng.dirichlet(np.ones(120))
        y = rng.normal(size=120)
        m, d, b = fit.solve(x, y, w)
        design = np.column_stack([np.ones(120), (x - m) / d])
        reg = np.sqrt(0.1) * np.eye(12)[1:]
        mat = np.vstack((np.sqrt(w[:, None]) * design, reg))
        target = np.r_[np.sqrt(w) * y, np.zeros(11)]
        np.testing.assert_allclose(
            b, np.linalg.lstsq(mat, target, rcond=None)[0], atol=1e-12, rtol=0
        )
