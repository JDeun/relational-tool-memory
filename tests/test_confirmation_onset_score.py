import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_onset_score as m


class TestOnsetScore(unittest.TestCase):
    def test_marginal(self):
        rng = np.random.default_rng(5535)
        old, flat = rng.uniform(size=(2, 2, 15))
        prob = rng.random((2, 2, 15))
        d = np.log(prob[1, 0] / prob[0, 0])
        evidence = np.log(prob[:, 1] / prob[:, 0])
        log = np.stack((np.zeros_like(evidence), evidence), axis=1)
        result = m.alternatives(old, flat, log, d)
        oracle = (np.stack([old, flat], axis=1) * prob).sum((0, 1)) / prob.sum((0, 1))
        np.testing.assert_allclose(result[10], oracle)
        np.testing.assert_allclose(result[4], (old[0] + flat[0]) / 2)
        np.testing.assert_allclose(result[9], (old[1] + flat[1]) / 2)
        np.testing.assert_array_equal(result[1], old[0])
        np.testing.assert_array_equal(result[6], old[1])

    def test_extreme(self):
        old = np.array([[0.1, 0.2], [0.6, 0.4]])
        log = np.zeros((2, 2, 2))
        log[:, 1] = [1000.0, -1000.0]
        out = m.alternatives(old, 1 - old, log, np.zeros(2))
        np.testing.assert_allclose(out[0], [0.9, 0.2])
        np.testing.assert_allclose(out[4], [0.5, 0.5])
        log[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            m.alternatives(old, old, log, np.zeros(2))
