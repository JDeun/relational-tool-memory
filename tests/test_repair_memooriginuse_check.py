"""Synthetic cross-checks of display scoring and stratified direct comparisons."""

import unittest

import numpy as np
from rtm_repair_memooriginuse_check import check


def fixture():
    truth = np.arange(8192).reshape(1024, 8) % 4
    target = np.tile([[6, 6], [6, 7], [7, 6], [7, 7]], (32, 1, 1))
    target[1::2] = 13 - target[1::2]
    states = np.repeat(truth[..., None], 25, axis=2)
    states[:512, :, 6] ^= 1
    states[..., 12] ^= 1
    states[..., 24] ^= 3

    # Methods that fail deliberately flip only request 0. Neither state
    # corruption above can cancel that isolated error.
    right = np.zeros((2, 2, 32, 2, 22), dtype=bool)
    right[:, 0] = True
    right[:, 1, :, :, 0] = True
    right[1, 1, :16, :, 0] = False
    right[:, 1, :16, :, 1] = True
    right[:, 1, :, 0, 3] = True
    right[:, 1, ::2, :, 8] = True
    right[:, 1, 1::2, :, 21] = True
    amount = np.broadcast_to(
        target[:, :, None, :, None], (2, 2, 32, 4, 2, 2, 22)
    ).copy()
    first = amount[..., 0, :]
    first[:] = np.where(right[:, :, :, None], first, 13 - first)

    by_pair = np.zeros((2, 2, 32, 25, 22), dtype=np.int64)
    by_pair[:] = 256 * right.sum(axis=3)[:, :, :, None]
    by_pair[:, :, :16, 6] = 0
    by_pair[:, :, :, [12, 24]] = 0
    states_correct = np.full(25, 8192, dtype=np.int64)
    states_correct[[6, 12, 24]] = [4096, 0, 0]
    counts = by_pair.sum(axis=2)
    delta = np.array([[1, 0.5, 0.5, 1, 0.5, 0.5], [0.5, 0, 0, 0.5, 0, 0]])
    interval = np.repeat(delta[..., None], 2, axis=-1)
    # All competitors except the direct methods are constant within each
    # language. The strongest direct method covers the more frequent parity.
    draw = np.random.default_rng(814002).integers(16, size=(4096, 2, 16))
    odd = (draw % 2).mean(axis=(1, 2))
    interval[0, 5] = np.percentile(np.minimum(odd, 1 - odd), [2.5, 97.5])
    interval[1, 5] = interval[0, 5] - 0.5
    z = {
        "byPair": by_pair,
        "counts": counts,
        "rate": counts / 16384,
        "stateCounts": states_correct,
        "delta": delta,
        "interval": interval,
        "improved": np.array([True, False]),
        "internal": np.array([True, False]),
    }
    return truth, target, {"states": states, "amount": amount}, z


class OriginUseCheck(unittest.TestCase):
    def test_joint_hits_and_new_best_direct_on_each_draw(self):
        truth, target, h, z = fixture()
        result = check(truth, target, h, z)
        for name in ("counts", "delta", "interval"):
            np.testing.assert_array_equal(result[name], z[name])
        self.assertLess(result["interval"][0, 5, 0], 0.5)
        self.assertEqual(result["counts"][0, 1, 18, 3], 8192)

    def test_one_failed_request_costs_a_whole_display(self):
        truth, target, h, z = fixture()
        action = h["amount"][0, 0, 0, 1, 1, :, 0]
        action[1] = 13 - action[1]
        # One specific state occurs 64 times in this pair, in each policy.
        z["byPair"][0, 0, 0, :, 0] -= 64
        # A wrong low bit cancels an error in request 1 at this display.
        z["byPair"][0, 0, 0, [6, 12, 24], 0] = [64, 64, 0]
        z["counts"] = z["byPair"].sum(axis=2)
        z["rate"] = z["counts"] / 16384
        check(truth, target, h, z)
        action[0] = 13 - action[0]
        # With both requests flipped, only the two-bit error cancels.
        z["byPair"][0, 0, 0, [6, 12, 24], 0] = [0, 0, 64]
        z["counts"] = z["byPair"].sum(axis=2)
        z["rate"] = z["counts"] / 16384
        check(truth, target, h, z)

    def test_reject_changed_statistics_and_policy_rows(self):
        truth, target, h, z = fixture()
        for name in z:
            wrong = z[name].copy()
            wrong.flat[0] = 0 if wrong.flat[0] else 1
            with self.subTest(name=name), self.assertRaises(AssertionError):
                check(truth, target, h, {**z, name: wrong})
        h["states"][0, 2, 18] ^= 1
        with self.assertRaisesRegex(AssertionError, "byPair"):
            check(truth, target, h, z)

    def test_invalid_input(self):
        truth, target, h, z = fixture()
        with self.assertRaisesRegex(ValueError, "truth"):
            check(truth[:, :7], target, h, z)
        h["amount"][0, 0, 0, 0, 0, 0, 0] = 8
        with self.assertRaisesRegex(ValueError, "amount"):
            check(truth, target, h, z)
