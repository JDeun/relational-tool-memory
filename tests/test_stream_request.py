import unittest

import numpy as np
import rtm_carry_online_budget_stream_request as request


class TestRequest(unittest.TestCase):
    def test_marginal(self):
        rng = np.random.default_rng(451)
        log = rng.normal(size=(2, 64)) - 950
        x = np.arange(64)
        k = x % 4
        y = np.zeros_like(x)
        result = request.marginal(log, x, k, y)
        for future in (64, 128, 192):
            np.testing.assert_array_equal(
                result, request.marginal(log, x ^ future, k, y)
            )
        prob, evidence, n, d = result
        for prior in (0.0, 0.3, 1.0):
            got = request.choices(prob, evidence, np.full(64, prior))
            np.testing.assert_allclose(
                got[0],
                ((1 - prior) * n[0] + prior * n[1])
                / ((1 - prior) * d[0] + prior * d[1]),
                rtol=0,
                atol=1e-12,
            )
        with self.assertRaises(ValueError):
            request.marginal(log, x, k + 5, y)

    def test_equal_models(self):
        log = np.zeros((2, 64))
        x = np.arange(64)
        p, l, _, _ = request.marginal(log, x, x % 4, np.zeros_like(x))
        v = request.choices(p, l, np.linspace(0.01, 0.99, 64))
        np.testing.assert_allclose(
            v, np.broadcast_to(p[0], v.shape), atol=1e-14, rtol=0
        )

    def test_prefix_independent_of_batch_position(self):
        x = np.arange(18) % 5
        k = x % 4
        log = np.random.default_rng(55).normal(size=(2, 64))
        v = request.marginal(log, x, k, np.zeros_like(x))
        np.testing.assert_array_equal(v, v[..., x])
