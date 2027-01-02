"""R1830. Validate competing probabilities and the value of a check by enumeration."""

import unittest

import numpy as np
import rtm_trust_analog_posterior as study


class Posterior(unittest.TestCase):
    def test_posterior(self):
        rng = np.random.default_rng(183001)
        m = rng.random((10, 7))
        bits = rng.integers(2, size=m.shape)
        for pi in study.PRIOR:
            ref = []
            for j in range(8):
                truth = np.logical_xor(bits, study.trial.MASKS[j])
                likelihood = np.where(truth, m, 1 - m).prod(1)
                ref.append(likelihood * (pi if j == 0 else (1 - pi) / 7))
            x = np.stack(ref, 1)
            np.testing.assert_allclose(
                study.posterior(bits, m, pi), x / x.sum(-1, keepdims=True)
            )

    def test_value(self):
        rng = np.random.default_rng(183002)
        h = rng.random((24, 8))
        r = rng.dirichlet(np.ones(8), size=24)
        v = rng.random(24)
        pick, baseline, yes, no = study.decision(r, h, v)
        unverified = (r * (h - baseline) ** 2).sum(1)
        benefits = []
        for j in range(7):
            confirmed = np.where(np.arange(8) == j + 1, yes[:, j, None], no[:, j, None])
            risk = (r * (h - confirmed) ** 2).sum(1)
            benefits.append((unverified - risk) * v)
            self.assertTrue((risk <= unverified + 1e-14).all())
        np.testing.assert_array_equal(pick[0], np.argmax(benefits, axis=0))

    def test_clean_and_ties(self):
        self.assertFalse(study.HIT[0].any())
        np.testing.assert_array_equal(study.HIT[1:, 0], np.eye(7, dtype=bool))
        r = study.posterior(np.zeros((1, 7)), np.ones((1, 7)), 0.5)
        choice, b, _, no = study.decision(r, np.ones((1, 8)), np.zeros(1))
        np.testing.assert_allclose(no, 1)
        np.testing.assert_allclose(b, 1)
        self.assertEqual(choice.max(), 0)
