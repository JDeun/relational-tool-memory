"""R927. Direct enumeration of both targets and continuity under odds perturbation."""

import unittest

import numpy as np
import rtm_recheck_robust as robust


class StressTest(unittest.TestCase):
    def test_analytic_value_and_endpoints(self):
        x = np.random.default_rng(92701).dirichlet(np.ones(12), 32).reshape(32, 3, 2, 2)
        factors = np.geomspace(0.25, 4, 33)
        gains = np.array(robust.gains(x, factors))
        np.testing.assert_allclose(
            gains[16], robust.p.metrics(x)["value"], atol=1e-12, rtol=0
        )
        np.testing.assert_allclose(
            gains.min(0), np.minimum(gains[0], gains[-1]), atol=1e-12, rtol=0
        )
        for k, g in zip(factors, gains, strict=True):
            for row, expected in zip(x, g, strict=True):
                world = row.copy()
                world[2] *= k
                world /= world.sum()
                p = row[:, :, 1].sum()
                delta = 0
                for d in (0, 1):
                    q = row[:, d, 1].sum() / row[:, d, :].sum()
                    for y in (0, 1):
                        delta += world[:, d, y].sum() * ((p - y) ** 2 - (q - y) ** 2)
                self.assertAlmostEqual(expected, delta)

    def test_uninformative_reply(self):
        x = np.ones((1, 3, 2, 2)) / 12
        np.testing.assert_allclose(robust.gains(x), 0, atol=1e-14)
