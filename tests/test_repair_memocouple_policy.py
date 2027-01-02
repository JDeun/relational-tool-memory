import unittest

import numpy as np
import rtm_repair_memocouple_policy as p
import rtm_repair_memoprior_score as s


class JointTest(unittest.TestCase):
    def test_independent(self):
        plan = np.array(
            [
                [[p.prior.action(a, b, k) for k in (2, 1)] for b in range(5)]
                for a in range(5)
            ]
        )
        for a, b in p.prior.RATES:
            np.testing.assert_allclose(
                p.selection(a, b, [a * b] * 4),
                s.allocation(plan, a, b),
                atol=1e-14,
                rtol=0,
            )

    def test_endpoint(self):
        np.testing.assert_allclose(
            p.selection(0.2, 0.2, [0.2] * 4), [[1, 0, 0], [1, 0, 0]]
        )
        np.testing.assert_allclose(p.selection(0, 1, [0] * 4), [[0, 1, 0], [0, 1, 0]])
        with self.assertRaises(ValueError):
            p.selection(0.1, 0.2, [0.15] * 4)
        with self.assertRaises(ValueError):
            p.selection(0.7, 0.6, [0.1] * 4)

    def test_linear(self):
        a, b = 0.05, 0.35
        lo, hi = [p.selection(a, b, [x, 0.01, 0.02, 0.04]) for x in (0, a)]
        np.testing.assert_allclose(
            p.selection(a, b, [0.025, 0.01, 0.02, 0.04]), (lo + hi) / 2
        )
