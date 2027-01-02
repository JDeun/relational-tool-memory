"""Hold hidden orientation probability fixed and require the prespecified uncertainty margin."""

import unittest

import numpy as np
import rtm_failure_log_null_score as s


class TestNull(unittest.TestCase):
    def test_order_is_equiprobable_even_for_a_confident_policy(self):
        rng = np.random.default_rng(734)
        law = rng.dirichlet([1.0, 2.0, 0.2], size=(13, 8))
        pos = rng.dirichlet([1.0, 2.0, 1.0], size=(13, 8))
        neg = rng.dirichlet([1.0, 3.0, 0.1], size=(13, 8))
        pay = np.arange(13) % 2 == 0
        c = {
            "yes": pos,
            "no": neg,
            "mixed": law,
            "pay": pay,
            "posterior": np.full(13, 0.99),
        }
        expected = np.where(
            pay,
            0.5 * (s.branch(law, pos) + s.branch(law, neg)) + 0.005,
            s.branch(law, law),
        )
        np.testing.assert_allclose(s.evaluate(law, c), expected, atol=1e-12, rtol=0)
        c.update({"yes": neg, "no": pos, "posterior": np.full(13, 0.01)})
        np.testing.assert_allclose(s.evaluate(law, c), expected, atol=1e-12, rtol=0)

    def test_paired_bound_is_not_only_point_estimate(self):
        x = np.full((2, 5, 16384), 0.08)
        x[:, 3] += 0.003
        x[:, 0] += 0.0009
        x[1, 0, ::2] += 0.01
        x[1, 0, 1::2] -= 0.01
        result = s.analyze(x)
        np.testing.assert_allclose(result["harm"][:, 0], 0.0009, atol=1e-12, rtol=0)
        np.testing.assert_array_equal(result["passed"], [True, False])
        x[0, 3] = 0.081
        self.assertFalse(s.analyze(x)["passed"].any())
