import unittest

import numpy as np

from research.runtime.rtm_duration_hedge import EXPERTS, PRIOR, predict


class TestHedge(unittest.TestCase):
    def test_competition(self):
        x = np.random.default_rng(5350).normal(size=(4, 28))
        w, q, s = predict(x)
        capital = np.tile(PRIOR[:, None], (1, 4))
        for j in range(28):
            weights = capital / capital.sum(0)
            np.testing.assert_allclose(weights, w[:, :, j])
            np.testing.assert_allclose(
                q[0, :, j], (weights * q[1:][EXPERTS, :, j]).sum(0)
            )
            capital *= np.exp(s[1:][EXPERTS, :, j])
            np.testing.assert_allclose(
                capital.sum(0), np.exp(s[0, :, : j + 1].sum(-1)), atol=1e-12
            )

    def test_equal_and_future(self):
        v = np.zeros(5)
        w, q, s = predict(v)
        np.testing.assert_allclose(q[0], 0.5)
        np.testing.assert_allclose(s[0], 0.0, atol=1e-14)
        v[3:] = 5.0
        np.testing.assert_array_equal(predict(v)[0][:, :4], w[:, :4])
