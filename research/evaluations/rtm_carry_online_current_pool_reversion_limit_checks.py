"""Test the hindsight bounds separately from the trained decision."""

import unittest

import numpy as np
import rtm_carry_online_current_pool_reversion_limit as limit
import torch


class Limits(unittest.TestCase):
    def test_four_corners(self):
        rng = np.random.default_rng(279701)
        f = rng.uniform(0.3, 0.7, 100)
        g, a = rng.uniform(-0.1, 0.1, (2, 100))
        y, b = rng.uniform(size=(2, 100))
        points = [f, f + g, f + a, f + g + a, b]
        for (name, p, w), n in zip(
            limit.projections(y, f, g, a, b), (2, 4, 5), strict=True
        ):
            lo, hi = np.min(points[:n], axis=0), np.max(points[:n], axis=0)
            np.testing.assert_allclose(w, hi - lo, atol=1e-14)
            np.testing.assert_allclose(p, np.median([lo, y, hi], axis=0), atol=1e-14)
            self.assertTrue(
                ((p - y) ** 2 <= (np.stack(points[:n]) - y) ** 2 + 1e-14).all(), name
            )

    def test_collapsed(self):
        f = np.array([0.3, 0.6, 0.8])
        for _, p, w in limit.projections(np.array([0.0, 1.0, 0.5]), f, f * 0, f * 0, f):
            np.testing.assert_array_equal(p, f)
            np.testing.assert_array_equal(w, f * 0)

    def test_ignoring_can_be_necessary(self):
        f = np.array([0.5, 0.5])
        y = np.array([0.0, 1.0])
        b = np.array([0.25, 0.75])
        ps = [p for _, p, _ in limit.projections(y, f, f * 0.2, -f * 0.2, b)]
        self.assertTrue(np.all((ps[1] - y) ** 2 > (b - y) ** 2))
        np.testing.assert_array_equal(ps[2], b)

    def test_zero_product(self):
        fit = limit.fit
        x = torch.ones((1, 20), dtype=torch.float64)
        common = x[0] * 0
        for k in fit.FIT:
            _, init = fit.joint.initialize(k)
            for nonzero in (False, True):
                t = torch.zeros((4, 20), dtype=x.dtype)
                if nonzero:
                    t[:, :14] = init[1:]
                t.requires_grad_()
                z = torch.zeros(4, dtype=x.dtype, requires_grad=True)
                fit.strength(z, t, common, x).sum().backward()
                self.assertEqual(float(t.grad.abs().max()), 0.0)
                self.assertEqual(bool(z.grad.abs().max() > 0), nonzero)


if __name__ == "__main__":
    unittest.main()
