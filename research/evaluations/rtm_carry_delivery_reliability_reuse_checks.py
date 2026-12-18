"""Inject suffix leakage and compare router bounds with enumerated convex weights."""

import unittest

import numpy as np
import rtm_carry_delivery_reliability_router as router

reuse = router.reuse


class ReuseChecks(unittest.TestCase):
    def test_suffix_changes_stop(self):
        decisions = np.zeros((1, 2, 256), dtype=int)
        decisions[:, 0] = 1
        decisions[:, 1] = np.arange(256) % 2
        self.assertEqual(reuse.audit_decisions(decisions), 256)
        for k in (0, 1):
            bad = decisions.copy()
            bad[0, k, -1] += 1 if k == 0 else -1
            with self.assertRaises(AssertionError):
                reuse.audit_decisions(bad)

    def test_mutated_observation(self):
        left, right, count = reuse.pairs(np.array([[0, 2, 3]]), np.array([[0, 1, 2]]))
        self.assertEqual(count, 4)
        v = np.array([[[0.0, 0.0, 0.0], [0.0, 0.0, 2.0], [0.0, 1.0, 3.0]]])
        self.assertEqual(reuse.discrepancy(v, left, right), 0.0)
        v[0, 1, 1] = 2.0
        with self.assertRaises(AssertionError):
            reuse.discrepancy(v, left, right, 1e-10)

    def test_routing(self):
        rng = np.random.default_rng(202401)
        state = rng.uniform(size=(64, 3))
        z, a, b = state.T
        keep = a + z * (b - a)
        signal = rng.normal(size=(3, 64))
        signal[:, ::8] = 0
        y = rng.integers(2, size=64)
        pred = keep + router.ranges.change(z, np.tanh(signal)) * (b - a)
        soft, hard, _ = router.ceiling(pred, signal, keep, state, y)
        values = np.vstack([pred, keep])
        weights = np.vstack([np.eye(4), rng.dirichlet(np.ones(4), size=100)])
        oracle = (keep - y) ** 2 - ((weights @ values - y) ** 2).min(0)
        np.testing.assert_allclose(oracle, soft, atol=1e-14)
        signs = keep + router.ranges.change(z, np.sign(signal)) * (b - a)
        alt = (keep - y) ** 2 - ((np.vstack([signs, keep]) - y) ** 2).min(0)
        np.testing.assert_allclose(alt, hard, atol=1e-14)

    def test_weighted_count(self):
        v = np.zeros((384, 9, 64))
        v[:, 0, 1] = 1.0
        v[:, 1, 1] = -1.0
        out = reuse.measure(v, v != 0, np.ones((2, 384)))
        self.assertAlmostEqual(out["conditional"], 7 / 9)
        self.assertAlmostEqual(out["contribution"], 7 / 16 / 64)
        self.assertAlmostEqual(out["weightedCount"], 384 * 9 / 16)
