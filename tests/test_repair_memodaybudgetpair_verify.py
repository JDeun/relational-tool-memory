"""Synthetic source strata and exhaustive eight-policy assignments."""

import unittest

import numpy as np
import rtm_repair_memodaybudgetpair_verify as verify


class BudgetPairTest(unittest.TestCase):
    def setUp(self):
        k = np.arange(64) % 8
        self.calls = (k < 3).astype(np.int64)
        self.target = np.zeros((64, 4), dtype=np.int64)
        self.pred = np.repeat(
            np.stack((k >= 6, (k < 3) | (k == 6), (k == 5) | (k == 7)))[..., None],
            4,
            axis=-1,
        ).astype(np.int64)
        self.wall = np.repeat([[1e-6], [2.0], [4.0]], 64, axis=1)
        self.tokens = np.repeat([[0], [20], [40]], 64, axis=1)
        self.weights = np.zeros((6, 64, 3))
        self.weights[:3] = np.eye(3)[:, None]
        self.weights[3, :, 2] = self.calls
        self.weights[4, :, 2] = 3 / 8
        self.weights[5, :, 2] = (1 - self.calls) * 3 / 5
        self.weights[3:, :, 1] = 1 - self.weights[3:, :, 2]

    def replay(self):
        return verify.replay(
            self.calls, self.weights, self.pred, self.target, self.wall, self.tokens
        )

    def test_allocation_counts_and_stratum_flips(self):
        rows = list(verify.allocations(self.calls[:8]))
        self.assertEqual([len(r) for r in rows], [1, 1, 1, 1, 56, 10])
        result = self.replay()
        np.testing.assert_array_equal(result["gain"], [96, 0, 32])
        np.testing.assert_array_equal(result["loss"], [0, 32, 32])
        np.testing.assert_allclose(result["hits"], [192, 128, 192, 224, 152, 108.8])
        np.testing.assert_allclose(result["wallMs"], [64e-6, 128, 256, 176, 176, 176])
        np.testing.assert_array_equal(result["tokens"][3:], 1760)
        self.assertTrue(result["passed"])

    def test_ratio_of_expectations_and_time_limit(self):
        self.wall[2, self.calls == 1] += 1
        result = self.replay()
        self.assertFalse(result["passed"])
        self.assertAlmostEqual(result["goodput"][4], 152000 / 185)

    def test_weights_cannot_move_pair_to_another_policy(self):
        self.weights[3, [0, 3]] = self.weights[3, [3, 0]]
        with self.assertRaises(AssertionError):
            self.replay()

    def test_reject_inconsistent_direct_or_missing_verification(self):
        self.pred[0, 7, 0] = 0
        with self.assertRaisesRegex(AssertionError, "inconsistent direct"):
            self.replay()
        self.pred[0, 7, 0] = 1
        self.calls[0] = 0
        with self.assertRaises(ValueError):
            self.replay()
