"""R7911 synthetic pooled costs and three-way audit decisions."""

import unittest
from math import comb

import numpy as np
import rtm_repair_memomasknumskip_verify as verifier
from rtm_repair_memopreciseaudit_verify import _policy as _audit_policy


def _law(p):
    return np.array([comb(12, i) * p**i * (1 - p) ** (12 - i) for i in range(13)])


def _example():
    # One quarter of method 5 reads the earlier record, half reads the
    # recent one and one quarter abstains. Other methods always choose A.
    old = np.ones((2, 64, 2, 2, 2, 17), dtype=np.int8)
    old[0, :32, ..., 5] = 1 - 2 * np.arange(2)[:, None]
    old[0, 32:, ..., 5] = 0
    old[1, ..., 5] = 1 - 2 * np.arange(2)
    policy = _audit_policy()
    policy["cost"] = np.array([0.25, 0.5])
    action = np.zeros_like(policy["action"])
    action[:, :, 1:] = policy["action"][:, :, :5]
    policy["action"] = action

    # Compute all three losses in quarter units before integrating.
    i, j, k = np.indices((13, 13, 13))
    skip, early, late = i + 2 * j, j + 2 * k, i + 2 * k
    call = np.minimum(early, late) < skip
    share = (early < late) + 0.5 * (early == late)
    for row, (a, b) in enumerate(policy["rates"]):
        for col, c in enumerate(policy["error"]):
            mass = _law(a)[i] * _law(b)[j] * _law(c)[k]
            best = action[row, col, 0]
            best[0, 0] = mass[~call].sum()
            best[1, 1] = (mass * call * share).sum()
            best[2, 0] = (mass * call * (1 - share)).sum()

    votes = np.zeros((2, 64, 2, 2, 2, 19), dtype=np.int8)
    votes[..., 0] = 1 - 2 * np.arange(2)
    votes[..., 3] = 1 - 2 * np.arange(2)[:, None]
    votes[1, :4] *= -1
    groups = np.full((2, 16, 5, 4, 19, 6), 0.5)
    groups[..., 0, :] = groups[..., 3, :] = 0
    a, b = policy["rates"].T[:, :, None, None]
    c = policy["error"][:, None]
    for slot, (left, right) in enumerate(((a, b), (c, b), (a, c))):
        normal, swap = action[..., slot, 0], action[..., slot, 1]
        groups[..., 0, :] += normal * (1 - right) + swap * (1 - left)
        groups[..., 3, :] += normal * (1 - left) + swap * (1 - right)
    groups[1, 0] = 1 - groups[1, 0]
    scores = {"groups": groups, "summary": groups.mean((1, 2, 3))}
    return {"vote": old}, {"vote": votes}, policy, scores


class TestSkipVerify(unittest.TestCase):
    def test_half_points_across_both_truths_and_orders(self):
        old = np.zeros((2, 64, 2, 2, 2, 17), dtype=np.int8)
        np.testing.assert_array_equal(verifier._cost({"vote": old}), [0, 0])
        old[1, -1, 1, 1, 0, 5] = 1
        np.testing.assert_array_equal(
            verifier._cost({"vote": old}), [-1 / 1024, 1 / 1024]
        )
        old[0, 0, 0, 1, 1, 5] = -1
        np.testing.assert_array_equal(verifier._cost({"vote": old}), [0, 2 / 1024])

    def test_minimum_loss_ties(self):
        cost = (0.25, 0.5)
        for counts in ((2, 2, 2), (6, 2, 4), (1, 2, 2)):
            self.assertEqual(verifier._tickets(*counts, cost), (2, 0, 0))
        self.assertEqual(verifier._tickets(2, 2, 1, cost), (0, 1, 1))
        self.assertEqual(verifier._tickets(7, 1, 3, cost), (0, 2, 0))
        self.assertEqual(verifier._tickets(2, 5, 4, cost), (0, 0, 2))

    def test_all_audit_histories_and_final_roles(self):
        old, z, x, y = _example()
        result = verifier.verify(old, z, x, y)
        np.testing.assert_allclose(result["groups"], y["groups"], atol=1e-12, rtol=0)

    def test_corruption(self):
        old, z, x, y = _example()
        for values, key in ((x, "cost"), (x, "action"), (y, "groups"), (y, "summary")):
            with self.subTest(key=key):
                saved = values[key].copy()
                values[key].flat[0] += 0.01
                with self.assertRaisesRegex(AssertionError, key):
                    verifier.verify(old, z, x, y)
                values[key] = saved
