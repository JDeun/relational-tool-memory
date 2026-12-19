"""Check the routing bound at fixed predictions, binary targets and interior optima."""

import unittest

import numpy as np
import rtm_carry_online_current_pool_response_routing_bound as study


class Routing(unittest.TestCase):
    def test_projection(self):
        pred = np.array([[0.1, 0.3, 0.5], [0.1, 0.9, 0.6]])
        y = np.array([1.0, 0.5, 0.0])
        b = np.array([0.5, 0.4, 0.7])
        values = study.bound(pred, y, b)
        np.testing.assert_allclose(values[-4], [-0.56, 0.01, 0.24])
        np.testing.assert_allclose(values[-3], [-0.56, 0.0, 0.0])
        np.testing.assert_allclose(values[-2], [0.0, 0.01, 0.24])
        np.testing.assert_array_equal(values[-1], [0.0, 1.0, 1.0])

    def test_binary(self):
        rng = np.random.default_rng(2980)
        p = rng.random((3, 5, 11))
        y = rng.integers(0, 2, (1, 11))
        b = rng.random((3, 11))
        values = study.bound(p, y, b)
        np.testing.assert_array_equal(values[:, -4], values[:, :5].max(1))
        for w in rng.dirichlet(np.ones(5), size=32):
            mix = np.einsum("ijt,j->it", p, w)
            self.assertTrue(
                ((b - y) ** 2 - (mix - y) ** 2 <= values[:, -4] + 1e-14).all()
            )


if __name__ == "__main__":
    unittest.main()
