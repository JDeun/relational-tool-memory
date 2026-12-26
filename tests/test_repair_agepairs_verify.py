"""Synthetic inspection of switch estimation and independent trajectory replay."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_agepairs_verify as audit


class AgePairsVerification(unittest.TestCase):
    def setUp(self):
        # Historical signals reveal the old cause perfectly. Thus the number
        # of mixed pairs equals the exact number of switches in the pilot.
        self.count = np.zeros((2, 4, 4, 2), int)
        self.count[0, 3, 3, 0] = 1
        self.count[1, 0, 3, 1] = 1
        self.count[0, 0, 1, 0] = 1
        self.count[0, 3, 2, 0] = 1
        self.count[1, 1, 1, 0] = 1
        self.count[1, 2, 2, 0] = 1
        self.pairs = audit.pair_counts(self.count)
        self.counts = np.asarray(
            [
                (n - a - b, b, a)
                for n in (0, 4, 32)
                for b in range(n + 1)
                for a in range(n - b + 1)
            ]
        )
        self.sizes = self.counts.sum(1)

    def test_exact_beta_means_with_perfect_change_observation(self):
        np.testing.assert_array_equal(self.pairs, [[1, 0, 1], [0, 2, 0]])
        obtained = audit.posterior(self.counts, self.pairs)
        np.testing.assert_allclose(
            obtained, (self.counts[:, 1] + 1) / (self.sizes + 2), atol=1e-15, rtol=0
        )
        weights = audit.mixing(self.counts, self.pairs)
        np.testing.assert_array_equal(weights[:, 4].argmax(1), 577 + np.arange(7))
        for i, n in enumerate((4, 32), 2):
            np.testing.assert_allclose(
                weights[:, i, :577] @ obtained,
                (1 + n * audit.SWITCH) / (n + 2),
                atol=1e-14,
                rtol=0,
            )

    def test_partial_disclosure_and_rare_extreme_history(self):
        self.count[0, 3, 3, 0] = 7
        self.count[1, 0, 3] = [3, 4]
        pairs = audit.pair_counts(self.count)
        np.testing.assert_array_equal(pairs, [[16, 24, 58], [0, 56, 42]])
        # 32 all-negative pairs have likelihood proportional to (1-s)^32.
        obtained = audit.posterior(np.array([[32, 0, 0], [0, 0, 0], [0, 1, 0]]), pairs)
        np.testing.assert_allclose(
            obtained, [1 / 34, 0.5, (12 + 32 / 3) / 40], atol=1e-15, rtol=0
        )

    def test_all_rules_and_sign_frames(self):
        side = np.arange(64) % 2
        choice = np.zeros(audit.PANEL, np.int8)
        # Follow u for A and u*z for B. The policy is correct for both
        # requests if stable and only for A if the cause changed.
        for strong, u in np.ndindex(2, 2):
            sign = 2 * u - 1
            choice[:, 0, :, :, strong, u] = sign * np.where(
                (side != strong)[:, None], [-1, 1], [1, 1]
            )
        # Predict only when every calibration pair changed (or reference s=1).
        active = np.r_[self.counts[:, 1] == self.sizes, audit.SWITCH == 1]
        choice[:, 1] = choice[:, 0] * active[:, None, None, None, None, None]
        est = np.r_[(self.counts[:, 1] + 1) / (self.sizes + 2), audit.SWITCH]
        policy = {
            "switch": audit.SWITCH,
            "counts": self.counts,
            "choice": choice,
            "estimate": est,
        }
        rate = np.full((2, 6, 7, 5, 64), 0.5)
        for k, s in enumerate(audit.SWITCH):
            hit = 1 - s / 2
            rate[:, 0, k] = hit
            p = np.array([0, 0, s**4, s**32, int(s == 1)])
            rate[:, 1, k] = 0.5 + (hit - 0.5) * p[:, None]
        score = {"rate": rate, "mean": rate.mean(-1)}
        with patch.object(audit.tickets, "requested", return_value=(side, None)):
            result = audit.verify({}, self.count, policy, score)
            self.assertTrue(result["passed"])
            self.assertEqual(result["checked"], 26880)
            self.assertLess(result["maxError"], 1e-13)
            est[324] += 0.0001
            with self.assertRaisesRegex(ValueError, "posterior"):
                audit.verify({}, self.count, policy, score)

    def test_invalid_history(self):
        self.counts[-1] = self.counts[-2]
        with self.assertRaises(ValueError):
            audit.mixing(self.counts, self.pairs)
        with self.assertRaises(ValueError):
            audit.posterior(np.array([[0, 33, 0]]), self.pairs)
        self.count[0, :, 3] = 0
        with self.assertRaises(ValueError):
            audit.pair_counts(self.count)
