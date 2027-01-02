import unittest
from itertools import product
from math import comb

import numpy as np
import rtm_carry_online_budget_confirmation_source_stop_drift_audit as drift


def fixture(rates, arms=2):
    policy = np.zeros((arms, 4, 9, 9, 13), dtype=bool)
    losses = np.zeros((arms, 9, 9, 13, len(rates)))
    return policy, losses


class DriftAudit(unittest.TestCase):
    def test_random_decisions_against_complete_six_bit_paths(self):
        q = np.array([0.09, 0.31, 0.42, 0.58, 0.69, 0.91])
        policy, losses = fixture(q)
        rng = np.random.default_rng(42)
        policy[:, :, :2] = rng.random(policy[:, :, :2].shape) < 0.6
        for d in range(3):
            cells = losses[:, d, :, : 5 + d]
            cells[:] = rng.random(cells.shape)
        actual = drift.audit(policy, losses, q)
        self.assertEqual(actual.shape, (2, 4, 3, len(q)))
        self.assertEqual(actual.dtype, np.float64)
        expected = np.zeros_like(actual)
        magnitudes = [0.08, 0.19, 0.41]
        for i, p in enumerate(q):
            rank = [2, 1, 0, 0, 1, 2][i]
            laws = ([magnitudes[rank]], magnitudes, [magnitudes[2 - rank]])
            for old in range(9):
                weight = np.array(
                    [
                        sum(
                            comb(8, old) * rate**old * (1 - rate) ** (8 - old)
                            for mag in law
                            for rate in (0.5 + mag, 0.5 - mag)
                        )
                        / (2 * len(law))
                        for law in laws
                    ]
                )
                for bits in product((0, 1), repeat=6):
                    prob = p ** sum(bits) * (1 - p) ** (6 - sum(bits))
                    for arm, l in np.ndindex(2, 4):
                        length = (1, 4, 16, 64)[l]
                        hits = sum(bits[:4])
                        depth = 0
                        while policy[arm, l, depth, old, hits]:
                            hits += bits[4 + depth]
                            depth += 1
                        final = losses[arm, depth, old, hits, i]
                        expected[arm, l, :, i] += (
                            weight * prob * (final + 0.015 * depth / length)
                        )
        np.testing.assert_allclose(actual, expected, atol=1e-13, rtol=0)

    def test_mandatory_stop_and_endpoint_rates(self):
        q = np.array([0, 0.21, 0.79, 1])
        policy, losses = fixture(q)
        policy[1] = True
        losses[0, 0, :, :5] = 0.13
        losses[1, 8] = np.arange(13)[:, None] / 12
        actual = drift.audit(policy, losses, q)
        np.testing.assert_allclose(actual[0], 0.13, atol=1e-14, rtol=0)
        for l, length in enumerate((1, 4, 16, 64)):
            expected = q + 8 * 0.015 / length
            np.testing.assert_allclose(
                actual[1, l], np.tile(expected, (3, 1)), atol=1e-14, rtol=0
            )

    def test_one_magnitude_and_independent_sign(self):
        q = [0.23, 0.77]
        policy, losses = fixture(q)
        losses[:, 0, :, :5] = np.arange(9)[:, None, None] / 8
        np.testing.assert_allclose(
            drift.audit(policy, losses, q), 0.5, rtol=0, atol=1e-14
        )

    def test_reject_malformed_inputs(self):
        for q in (
            [],
            [0.5],
            [0.8, 0.2],
            [0.3, 0.3, 0.7, 0.7],
            [0.15, 0.75],
            [-0.1, 1.1],
            [0.1, np.nan],
            [0.1, 0.5, 0.9],
        ):
            with self.subTest(q=q), self.assertRaises(ValueError):
                drift.audit(*fixture(q), q)
        q = [0.16, 0.84]
        policy, losses = fixture(q)
        for bad in (policy.astype(float), policy[0], policy[..., :-1]):
            with self.assertRaises(ValueError):
                drift.audit(bad, losses, q)
        with self.assertRaises(ValueError):
            drift.audit(policy, losses[..., :1], q)
        losses[0, 0, 0, 0, 0] = np.inf
        with self.assertRaises(ValueError):
            drift.audit(policy, losses, q)
