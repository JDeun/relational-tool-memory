import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_pair_trust as t


class TestPairTrust(unittest.TestCase):
    def test_law(self):
        w = t.law(3)
        np.testing.assert_allclose(w[0], w[1, :, :, ::-1], rtol=0, atol=1e-14)
        np.testing.assert_allclose(
            w.sum((2, 4)) @ np.arange(9), 8 * np.array([t.Q, t.Q[::-1]])
        )

    def test_honest_vote(self):
        n = 3
        hits = np.arange(n + 1)[:, None]
        y = np.arange(32) % 2
        p = np.where(y, hits, n - hits) / n
        scores = t.evaluate(p[None], y)
        before = scores[0, :, 0, 3, 0, 0]
        q = np.array(t.Q)
        np.testing.assert_allclose(before, (1 - q) ** 2 + q * (1 - q) / n)
        np.testing.assert_allclose(scores[..., 4, 0, 3], 0.1356)
        np.testing.assert_allclose(scores[..., 4, 1, 3], 0.25)
        np.testing.assert_allclose(
            scores[0, :, 0, 2], scores[1, :, 0, 2], rtol=0, atol=1e-14
        )
        np.testing.assert_allclose(
            t.evaluate(1 - p[None], 1 - y), scores, rtol=0, atol=1e-14
        )

    def test_no_evidence(self):
        y = np.arange(32) % 2
        s = t.evaluate(np.full((1, 4, 32), 0.5), y)
        np.testing.assert_allclose(s[..., 0, 3], 0.1356)
        np.testing.assert_allclose(s[..., 1, 3], 0.25)
        with self.assertRaises(ValueError):
            t.evaluate(np.full((1, 4, 32), -1.0), y)
