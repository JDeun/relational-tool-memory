"""Verify conditional loss directly, including zero support and binding cases."""

import unittest

import numpy as np
import rtm_timing_limit as study


class LimitChecks(unittest.TestCase):
    def test_conditional_risk(self):
        rng = np.random.default_rng(1115)
        p = rng.dirichlet(np.ones(3), size=256)
        q = rng.uniform(size=p.shape)
        law = p[..., None] * np.stack((1 - q, q), axis=-1)
        center = (q * p).sum(-1)
        proposal = rng.uniform(size=len(center))
        outputs, _ = study.limit(law, proposal)
        a = outputs["direction"]

        def loss(pred):
            return q * (1 - pred[:, None]) ** 2 + (1 - q) * pred[:, None] ** 2

        delta = (loss(a) - loss(center)).max(-1)
        self.assertLessEqual(delta.max(), study.EPS + 1e-12)
        bound = abs(a - proposal) > 1e-7
        self.assertGreater(bound.sum(), 100)
        farther = a + np.sign(proposal - a) * 1e-8
        self.assertTrue(
            np.all((loss(farther) - loss(center)).max(-1)[bound] > study.EPS)
        )
        for x in (outputs["absolute"], outputs["direction"]):
            self.assertTrue(
                np.all(abs(x - center) <= abs(outputs["flat"] - center) + 1e-12)
            )

    def test_zero_support(self):
        law = np.array([[[0.1, 0.9], [0, 0], [0, 0]]])
        result, _ = study.limit(law, np.array([1.0]))
        self.assertAlmostEqual(result["direction"][0], 0.9 + np.sqrt(study.EPS))
        self.assertEqual(study.limit(law, np.array([0.9]))[0]["direction"][0], 0.9)
