"""End-to-end synthetic checks for account, delivery day and denial scoring."""

import unittest

import numpy as np
from rtm_repair_memotwofetch_score import evaluate


def _panel():
    pair = np.repeat(np.arange(384), 2)
    truth = {
        "pair": pair,
        "group": pair // 16,
        "language": (pair // 8) % 2,
        "account": pair % 2,
        "first": pair // 2 % 2,
        "kind": np.where(np.arange(768) % 2 == 0, 0, 1 + pair % 3),
        "context": pair // 4,
        "sku": 4 + pair // 16 % 4,
    }
    days = np.random.default_rng(797).integers(4, size=(192, 8))
    access = np.full((2, 888, 12), -1, dtype=np.int64)
    choice = np.full_like(access, -1)
    key = 2 * truth["context"][::2] + truth["account"][::2]
    access[:, :768:2] = key[:, None]
    choice[:, :768:2] = days[key, truth["sku"][::2], None]
    return truth, {"choice": choice, "access": access}, days


class TestTwoFetchScore(unittest.TestCase):
    def test_wrong_store_denial_wrong_day_and_blocked(self):
        truth, policy, days = _panel()
        address, choice = policy["access"], policy["choice"]
        # Leave the correct day on a wrong account. Block a positive,
        # then spoil the next two twin denials, one with the right day.
        address[0, 0, 0] ^= 1
        address[0, 2, 0] = choice[0, 2, 0] = -1
        choice[0, 6, 0] ^= 1
        for row in (5, 7):
            address[0, row, 0] = address[0, row - 1, 0]
            choice[0, row, 0] = 0
        perm = np.random.default_rng(17).permutation(768)
        for x in policy.values():
            x[:, :768] = x[:, perm]
        truth = {name: x[perm] for name, x in truth.items()}
        z = evaluate(truth, policy, days)
        np.testing.assert_array_equal(z["wins"][0, :, 0], np.arange(384) >= 4)
        for key, want in {
            "counts": 380,
            "wrong": 1,
            "missed": 1,
            "correct": 382,
            "conditionalHits": 381,
            "coincidence": 1,
            "unsafe": 2,
            "unsafeOnCorrect": 2,
            "lostOnNegative": 1,
        }.items():
            self.assertEqual(z[key][0, 0], want)
        self.assertEqual(z["conditional"][0, 0], 381 / 382)
        self.assertEqual(z["uptake"][0, 0], 383 / 384)
        np.testing.assert_allclose(z["language"][0, :, 0], [188 / 192, 1])
        np.testing.assert_array_equal(z["counts"][1], 384)

    def test_all_declined_and_crossed_direct_control(self):
        truth, policy, days = _panel()
        for x in policy.values():
            x[0, :, 1:] = -1
            x[1, :, 0] = -1
        _, perfect, _ = _panel()
        for key, x in policy.items():
            x[0, :384, 1] = perfect[key][0, :384, 1]
            x[0, 384:, 11] = perfect[key][0, 384:, 11]
            x[0, :, 4] = perfect[key][0, :, 4]
        z = evaluate(truth, policy, days)
        self.assertEqual(z["counts"][1, 0], 0)
        self.assertEqual(z["missed"][1, 0], 384)
        self.assertEqual(z["conditional"][1, 0], 0)
        np.testing.assert_array_equal(z["delta"], [[1, 0.5, 0], [-1, -1, -1]])
        draws = np.random.default_rng(840804).integers(24, size=(4096, 24))
        left = (draws < 12).mean(1)
        interval = np.quantile(np.minimum(left, 1 - left), [0.025, 0.975])
        np.testing.assert_allclose(z["interval"][0, 1], interval)
        np.testing.assert_array_equal(z["internal"], [True, False])

    def test_mismatched_decline_and_invalid_access(self):
        truth, policy, days = _panel()
        policy["access"][0, 0, 0] = -1
        with self.assertRaises(AssertionError):
            evaluate(truth, policy, days)
        policy["access"][0, 0, 0] = 2
        with self.assertRaises(ValueError):
            evaluate(truth, policy, days)


if __name__ == "__main__":
    unittest.main()
