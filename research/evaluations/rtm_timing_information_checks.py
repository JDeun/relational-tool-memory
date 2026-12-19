"""Verify the value-of-information calculation via binary expected losses."""

import unittest

import numpy as np
import rtm_timing_information as info


class BoundedCauseChecks(unittest.TestCase):
    def test_expected_loss(self):
        rng = np.random.default_rng(112701)
        law = rng.dirichlet(np.ones(6), 64).reshape(-1, 3, 2)
        center, pi, d, h = info.factors(law)
        outcomes = np.arange(2)
        for eps in info.GRID:
            r, v = info.signal(pi, d, h, eps)
            a = (center[:, None, None] - outcomes) ** 2
            b = ((center[:, None] + r)[..., None] - outcomes) ** 2
            np.testing.assert_allclose(
                (law * (a - b)).sum((1, 2)), v, atol=1e-14, rtol=0
            )
            for j in range(3):
                p = center + r[:, j]
                delta = (p[:, None, None] - outcomes) ** 2 - a
                harm = (delta * law).sum(-1) / pi
                self.assertLessEqual(harm.max(), eps + 1e-12)
                if eps == info.study.EPS:
                    q = center + d[:, j]
                    target = info.study.limit(law, q)[0]["direction"]
                    np.testing.assert_allclose(p, target, atol=1e-12, rtol=0)

    def test_deterministic(self):
        law = np.array([[[0.5, 0], [0, 0.5], [0, 0]]])
        _, pi, d, h = info.factors(law)
        r, v = info.signal(pi, d, h, 1.0)
        self.assertEqual(v.item(), 0.25)
        self.assertEqual(r[0, 2], 0.0)
        eps = info.threshold(pi, d, h)
        self.assertAlmostEqual(
            info.signal(pi, d, h, eps)[1].item(), info.TARGET, places=12
        )
        _, pi, d, h = info.factors(np.array([[[0.5, 0.5], [0, 0], [0, 0]]]))
        self.assertIsNone(info.threshold(pi, d, h))
