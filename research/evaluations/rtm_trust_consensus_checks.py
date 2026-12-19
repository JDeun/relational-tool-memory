"""Synthetic tests of the projection and agreement gates."""

import unittest

import numpy as np
import rtm_trust_consensus as gate


class TrustConsensus(unittest.TestCase):
    def test_bounds_and_disagreement(self):
        p = np.array([0.5, 0.4, 0.5, 0.7])
        off = np.array([0.2, 0.8, 0.5, 0.6])
        votes = np.array(
            [[0.1, 0.6, 0.1, 0.1], [0.3, 0.7, 0.5, 0.5], [0.4, 0.3, 0.7, 0.4]]
        )
        low, mid, high = gate.reduce(p, off, votes)
        np.testing.assert_allclose(low, [0.4, 0.4, 0.5, 0.6])
        np.testing.assert_allclose(mid, [0.3, 0.6, 0.5, 0.6])
        np.testing.assert_allclose(high, [0.2, 0.7, 0.5, 0.6])
        np.testing.assert_allclose(
            gate.reduce(1 - p, 1 - off, 1 - votes), 1 - np.stack([low, mid, high])
        )

    def test_constrained_rank_and_zero(self):
        rng = np.random.default_rng(995)
        x, y = (gate.task.unit(rng.uniform(size=(120, 3, 2))) for _ in range(2))
        phi = gate.task.features(x, y)
        self.assertEqual(np.linalg.matrix_rank(phi.reshape(-1, 36), tol=1e-10), 20)
        self.assertFalse(gate.task.features(x, x).any())
        np.testing.assert_allclose(phi.sum(1), 0, atol=1e-12)

    def test_no_teacher_leakage(self):
        rng = np.random.default_rng(994)
        x = rng.standard_normal((3, 100, 3, 36))
        s = rng.standard_normal((3, 100, 3))
        a, _ = gate.task.fit(x, s)
        s[1] *= -8
        b, _ = gate.task.fit(x, s)
        np.testing.assert_array_equal(a[1], b[1])
