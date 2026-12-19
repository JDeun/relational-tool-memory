"""Check supervised event separation, double-counting and observation normalization."""

import unittest

import numpy as np
import rtm_trust_execution_pairs as lib


class Execution(unittest.TestCase):
    def test_event_roles(self):
        rng = np.random.default_rng(130001)
        prior = np.array([0.1, 0.6, 0.3])
        base = rng.dirichlet(np.ones(4), size=(4, 3))
        obs = base * np.array([1, 1, 0, 0])
        phase = np.array([[0, 1, 1, 3], [0, 2, 2, 4]])
        y = np.array([[1, 1, 0, 1], [1, 0, 1, 1]])
        data = lib.evidence(prior, obs, base, phase, y)
        np.testing.assert_array_equal(
            data, lib.evidence(prior, obs, base, phase[::-1], y[::-1])
        )
        w = (
            prior
            * obs[0, :, 1]
            * base[1, :, ::2].sum(1)
            * base[2, :, 1::2].sum(1)
            * obs[3, :, 1]
        )
        np.testing.assert_allclose(data[1], w / w.sum(), atol=1e-12, rtol=0)
        np.testing.assert_allclose(
            np.exp(data[5]), obs[1, :, 1] * obs[2, :, 0], atol=1e-12, rtol=0
        )
        np.testing.assert_allclose(
            np.exp(data[4]), obs[1].sum(1) * obs[2].sum(1), atol=1e-12, rtol=0
        )
        for world, changed in ((0, 3), (1, 1)):
            edited = y.copy()
            edited[world, 1] ^= 1
            test = lib.evidence(prior, obs, base, phase, edited)
            self.assertGreater(abs(test[changed] - data[changed]).max(), 1e-5)
            for k in (0, 1, 2, 3, 4):
                if k != changed:
                    np.testing.assert_array_equal(data[k], test[k])
        y[0, 3] ^= 1
        with self.assertRaises(AssertionError):
            lib.evidence(prior, obs, base, phase, y)

    def test_conditional_log_likelihood(self):
        a = np.array([[0.2, 0.8]])
        t = np.array([[0.6, 0.4], [0.75, 0.25]])
        p = np.array([[0.4, 0.2]])
        q = p * np.array([[0.8, 0.3]])
        got = lib.logscore(a, t, np.log(p) - 900, np.log(q) - 900)
        w = a @ t
        self.assertAlmostEqual(got[0], np.log((w * q).sum() / (w * p).sum()), places=12)
