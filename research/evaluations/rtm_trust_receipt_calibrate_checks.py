"""Boundary and information separation tests for the transfer estimator."""

import unittest

import numpy as np
import rtm_trust_receipt_calibrate as fit


class CalibrateChecks(unittest.TestCase):
    def test_edges_and_interior(self):
        for y, expected in (
            ((0.2, 0.8), (0.2, 0.8)),
            ((-0.1, 0.6), (0, 0.6)),
            ((0.4, 1.2), (0.4, 1)),
            ((0.7, 0.1), (0.4, 0.4)),
            ((-1, -1), (0, 0)),
            ((2, 2), (1, 1)),
        ):
            ab, c = fit.solve(np.eye(2), np.array(y))
            np.testing.assert_allclose(ab, expected)
            np.testing.assert_allclose(c, np.clip(np.mean(y), 0, 1))

    def test_nonidentifiable_prefers_constant(self):
        for x in (np.zeros((5, 2)), np.tile([0.4, 0.6], (5, 1))):
            ab, c = fit.solve(x, np.arange(5) * 0.2)
            np.testing.assert_array_equal(ab, c)

    def test_transfer(self):
        rng = np.random.default_rng(179701)

        def sample(n):
            a, m = rng.random((2, 3, 2, n, 7))
            p = a[:, None] + (m - a)[:, None] * rng.random(
                (3, len(fit.tool.NAMES), 2, n, 7)
            )
            p[:, fit.tool.NAMES.index("use")] = a
            p[:, fit.tool.NAMES.index("omit")] = m
            return p

        train = sample(13)
        y = rng.integers(2, size=(13, 7))
        test = sample(9)
        params, p = fit.transfer(train, y, test)
        other, q = fit.transfer(train, y, test[:, :, :, ::-1])
        np.testing.assert_array_equal(params, other)
        np.testing.assert_array_equal(p, q[:, :, :, ::-1])
        for e, t, b in zip(fit.tool.RATES, train, params, strict=True):
            fitted = fit.apply(t, b)
            costs = [fit.source.loss(z, y, e).mean() for z in fitted]
            for k, v in zip(fit.METHODS, costs[:-1], strict=True):
                raw = fit.source.loss(t[fit.tool.NAMES.index(k)], y, e).mean()
                self.assertLessEqual(v, min(raw, costs[-1]) + 1e-12)
