"""Symmetry of source detection under the four observed sign reversals."""

import unittest

import numpy as np
import rtm_repair_recheck_value as value

policy = value.policy
detect = value.detect
score = value.score


class AttributionTests(unittest.TestCase):
    def test_detection_uses_activation_and_all_four_observations(self):
        rng = np.random.default_rng(11)
        checks = rng.random((4, 3, 2, 7, 4, 2)) * 0.5
        gate = np.array([[1, 0, 1], [0, 0, 0]], bool)
        z = detect.resolved(checks, gate)
        np.testing.assert_array_equal(z[..., 1], 0)
        np.testing.assert_allclose(
            z[..., 0], checks[:, [0, 2]].sum(-1).mean((1, 3, 4)) / 3
        )

    def test_replay_matches_per_topic_gain(self):
        rng = np.random.default_rng(12)
        signs = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])
        source = rng.uniform(0.01, 0.99, (2, 12, 1, 2)) * signs
        cond = rng.uniform(-1, 1, (2, 12, 1, 2)) * signs
        q = np.array([0.3, 0.65, 0.8, 0.5])
        gate = np.array([[1, 0, 1, 1], [0, 1, 0, 1]], bool)
        off = np.ones((2, 4), int)
        check, _ = policy.targets(q, source, gate.sum(0))
        target = np.array([0, 1, 1, 0])
        on = rng.integers(-1, 2, (4, 2, 12, 4), dtype=np.int8)
        parts = score.contracts(gate, off, target, cond)
        expected = score.estimates(on, parts, check)[2, :, :, 0]
        z = value.contribution(on, check, gate[0], target, cond)
        np.testing.assert_allclose(
            z.sum(-1), expected[3:6] - expected[7], rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(z[0, :, 0], z[1, :, 0], atol=1e-12, rtol=0)
        np.testing.assert_allclose(z[2], 0.5 * (z[0] + z[1]), atol=1e-12, rtol=0)

    def test_unrelated_source_can_benefit_from_conflict_check(self):
        signs = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])
        cond = signs[None, None] * 0.8
        checks, _ = policy.targets(np.array([1.0]), cond, np.ones(1))
        z = value.contribution(
            cond[None, ..., 0] / 0.8, checks, np.ones(1), np.ones(1), cond
        )
        self.assertGreater(z[0, 0, 1], 0)
        self.assertLess(z[1, 0, 1], 0)
        self.assertAlmostEqual(z[2, 0, 1], 0)
