import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_transfer as m


class UnseenCosts(unittest.TestCase):
    def test_condition(self):
        p = np.array([0.15, 0.6, 0.9])
        q = np.array([0.16, 0.23])
        joint = np.random.default_rng(42).random((3, 5, 2))
        joint /= joint.sum()
        cost = 0.0015
        out, trace = m.score(joint, p, q, q, cost)
        for j in range(5):
            expected = 0.0
            for i in range(3):
                for y in (0, 1):
                    for z in (0, 1):
                        f = trace[i, 2 + z] if trace[i, 1] else p[i]
                        expected += (
                            joint[i, j, y]
                            * (q[y] if z else 1 - q[y])
                            * ((f - y) ** 2 + cost * trace[i, 1])
                        )
            self.assertAlmostEqual(expected / joint[:, j].sum(), out[j + 1, 1])
        np.testing.assert_allclose(
            joint.sum((0, 2)) @ out[1:], out[0], atol=1e-13, rtol=0
        )

    def test_required_comparisons(self):
        s = np.ones((3, 8, 6, 6))
        s[:, 0, 0, :2] = 0.5
        s[0, -1, 0, 0] = 0.5
        s[1, m.ARMS.index("off"), 0, 1] = 0.4
        np.testing.assert_array_equal(m.qualify(s), [[1, 0], [0, 0], [1, 1]])
