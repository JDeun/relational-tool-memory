"""R1362. Feasibility and optimality of bounded projection."""

import unittest

import numpy as np
import rtm_trust_capped as study


class CapChecks(unittest.TestCase):
    def test_projection(self):
        rng = np.random.default_rng(136201)
        for k in study.CAPS:
            e, l, r = rng.random((3, 100))
            no = np.zeros_like(r, dtype=bool)
            for no_b, no_a in ((no, no), (~no, no), (no, ~no)):
                b, a, d = study.project(e, l, r, k, no_b, no_a)
                low = r / (r + k * (1 - r))
                high = k * r / (k * r + 1 - r)
                np.testing.assert_allclose(b + a + d, 1.0, rtol=0, atol=1e-12)
                np.testing.assert_array_equal(a[no_a], 0.0)
                np.testing.assert_array_equal(b[no_b], 0.0)
                # Test the variational inequality at every feasible vertex.
                for width in (low, high):
                    for z in (np.zeros_like(width), 1 - width):
                        x = np.where(no_a, 0.0, np.where(no_b, 1 - width, z))
                        gap = (a + d - e) * (x + width - a - d) + (a - l) * (x - a)
                        self.assertGreaterEqual(gap.min(), -1e-12)
                for i in range(10):
                    w = np.linspace(low[i], high[i], 41)
                    grid = (1 - w[:, None]) * np.linspace(0, 1, 41)
                    if no_b[i]:
                        grid = grid[:, [-1]]
                    if no_a[i]:
                        grid = grid[:, [0]]
                    cost = (grid + w[:, None] - e[i]) ** 2 + (grid - l[i]) ** 2
                    self.assertLessEqual(
                        (a[i] + d[i] - e[i]) ** 2 + (a[i] - l[i]) ** 2,
                        cost.min() + 1e-12,
                    )

    def test_zeros_and_identity(self):
        for i in range(1, 16):
            mass = np.array([(i >> j) & 1 for j in range(4)], dtype=float)
            z = (mass[:, None] / mass.sum() * [0.25, 0.75])[None, :, :]
            q = np.zeros(1)
            for k in study.CAPS:
                np.testing.assert_allclose(
                    study.adjust(z, q, q, k), z, rtol=0, atol=1e-12
                )
                study.adjust(z, q + 1, q - 1, k)

    def test_weak_evidence(self):
        z = np.array([[[0.49, 0.0], [0.3, 0.0], [0.201, 0.0], [0.009, 0.0]]])
        x = study.adjust(z, np.array([1.0]), np.array([-1.0]), 2)
        self.assertLess(x[:, 3].sum(), 0.018)
