import unittest

import numpy as np
import rtm_carry_online_budget_stream_feedback_score as m


class FeedbackScoreTests(unittest.TestCase):
    def test_direct_simulation(self):
        rng = np.random.default_rng(5388)
        n = 13
        w = rng.random(n)
        q = rng.random((9, 17, n))
        q[4] = 0
        q[5] = 1
        q[1] = 0.5
        prob = rng.random((3, 6, n))
        odds = rng.random((3, n))
        mass = rng.dirichlet(np.ones(3), size=n).T
        first = rng.random(n)
        y = rng.integers(2, size=n)
        mean = np.einsum("rn,rmn->mn", mass, m.decompose(prob, odds, first, y))
        actual = m.project(mean, w, w * q.mean(1), w * (q * q).mean(1))
        for j, k in enumerate([0] * 6 + m.INDICES):
            p = odds[:, None] + q[k] * (prob[:, j if j < 6 else 0] - odds)[:, None]
            gain = (first - y) ** 2 - (p - y) ** 2
            np.testing.assert_allclose(
                actual[j], w * (mass * gain.mean(1)).sum(0), atol=1e-14
            )

    def test_audit_names(self):
        old = np.random.default_rng(1).random((2, 36))
        new = np.zeros((2, 19))
        new[:, 12:] = old[:, m.AUDIT]
        full, e = m.append(new, old)
        self.assertEqual(e, 0.0)
        self.assertEqual(full.shape, (2, 48))
        np.testing.assert_array_equal(full[:, 12:], old)
