"""Test marginalization, reveal timing and reversible odds."""

import unittest

import numpy as np
import rtm_carry_online_current_evidence_score as score

trial = score.trial


class Evidence(unittest.TestCase):
    def test_weight(self):
        u = np.array([0.5, 0.8, 0.5, 0.75, 0.9])
        lag = np.arange(-1, 4)
        w = trial.weights(u[None], lag[None], np.array([False]))
        np.testing.assert_allclose(w[0, 0], [1, 1, 0.25, 0.75, 1])
        np.testing.assert_allclose(w[0, 1] ** 2, w[0, 0])
        np.testing.assert_allclose(w[0, 2], [1, 1, 0.25, 0.25, 0.25])
        for d, wrong in ((lag, True), (lag - 4, False)):
            np.testing.assert_array_equal(
                trial.weights(u[None], d[None], np.array([wrong])), 1
            )

    def test_unseen(self):
        steps = np.arange(56, 64)
        counts = 2 ** np.searchsorted(steps, np.arange(64), side="right")
        bits = np.concatenate([np.arange(k) % 2 for k in counts])
        tree = np.vstack((np.log(np.where(bits, 3.0, 1.0)), bits))
        u, a, b = trial.posterior(
            tree, 0, steps, np.array([1, 129, 0]), trial.mix.priors()[-1]
        )
        np.testing.assert_allclose(u[:, 0, 56], [27 / 28, 27 / 28, 0.75])
        np.testing.assert_array_equal(u[0, :, :63], u[1, :, :63])
        np.testing.assert_allclose(a[:, 0, 56], [1, 1, 0])
        np.testing.assert_allclose(b[:, 0, 56], [0, 0, 1])

    def test_rebound_ratio(self):
        w = np.ones((1, 9, 4))
        w[0, 0] = [1, 0.6, 0.65, 0.65]
        w[0, 1] = [1, 1, 0.5, 0.5]
        v = score.rates(w, np.zeros_like(w), np.zeros((1, 9), bool))
        self.assertEqual(v["rebounded"], 0.5)
        self.assertAlmostEqual(v["reboundedGivenReduction"], 8 / 9)
