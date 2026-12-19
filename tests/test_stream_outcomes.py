import unittest

import numpy as np
from rtm_carry_online_budget_stream_outcomes import allocation, posterior, priors


class TestPair(unittest.TestCase):
    def test_pairs(self):
        x = np.array([0.9, 0.5, 0.1, 0.4, 0.3, 0.3])
        np.testing.assert_array_equal(allocation(x), [1.0, 0.0, 0.0, 1.0, 0.5, 0.5])
        with self.assertRaises(ValueError):
            allocation(x[1:])
        q = priors(x)
        np.testing.assert_array_equal(q[..., ::2], q[..., 1::2])
        np.testing.assert_array_equal(
            q[:, :4], priors(x * [1.0, 1.0, -1.0, -1.0, 1.0, 1.0])[:, :4]
        )
        self.assertFalse(np.allclose(q[:, -1], priors(-x)[:, -1]))

    def test_support(self):
        p = np.array([0.0, 0.25, 0.5, 1.0])
        q = posterior(p, np.log(3.0) + 0 * p)
        np.testing.assert_allclose(q, [0.0, 0.5, 0.75, 1.0])
        with self.assertRaises(ValueError):
            posterior(2 * p, p)
