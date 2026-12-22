"""Synthetic transfer, paired display scoring and provider bootstrap tests."""

import unittest

import numpy as np
from rtm_repair_memooriginuse_metrics import metrics


def fixture():
    truth = np.tile(np.arange(8) % 4, (1024, 1))
    target = np.tile(6 + np.array([[0, 0], [0, 1], [1, 0], [1, 1]]), (32, 1, 1))
    target[1::2] = target[1::2, :, ::-1]
    states = np.repeat(truth[..., None], 25, axis=2)
    states[..., 12] ^= 1
    states[:, :2, 6] ^= 2
    states[..., 24] ^= 3
    correct = np.broadcast_to(target[:, :, None, :], (32, 4, 2, 2))
    amount = np.broadcast_to(correct[..., None], (2, 2, 32, 4, 2, 2, 22)).copy()
    amount[..., 0, 1:] = 13 - amount[..., 0, 1:]
    amount[..., 0, :, 1] = correct[:, :, 0, :]
    amount[:, :, :, 0, :, :, 3] = correct[:, 0]
    left = np.arange(32) % 16 < 8
    amount[..., 8][:, :, left] = correct[left]
    amount[..., 21][:, :, ~left] = correct[~left]
    return truth, target, {"amount": amount, "states": states}


class TransferMetrics(unittest.TestCase):
    def test_joint_decisions_and_clustered_controls(self):
        z = metrics(*fixture())
        self.assertEqual(z["byPair"].shape, (2, 2, 32, 25, 22))
        self.assertEqual(z["counts"].shape, (2, 2, 25, 22))
        np.testing.assert_array_equal(
            z["stateCounts"][[18, 12, 6, 24]], [8192, 0, 6144, 0]
        )
        np.testing.assert_array_equal(z["byPair"][:, :, :, 18, 0], 512)
        np.testing.assert_array_equal(z["byPair"][:, :, :, 18, 1], 256)
        np.testing.assert_array_equal(z["counts"][:, :, 18, 0], 16384)
        np.testing.assert_array_equal(z["rate"][:, :, 18, 2], 0)
        np.testing.assert_array_equal(
            z["delta"], np.tile([1, 0.25, 0.5, 1, 0.75, 0.5], (2, 1))
        )
        draw = np.random.default_rng(814002).integers(16, size=(4096, 2, 16))
        left = (draw < 8).mean((1, 2))
        ci = np.percentile(np.minimum(left, 1 - left), [2.5, 97.5])
        np.testing.assert_array_equal(z["interval"][:, 5], np.tile(ci, (2, 1)))
        np.testing.assert_array_equal(z["internal"], True)

    def test_direct_lookup_matches_histogram(self):
        rng = np.random.default_rng(190)
        truth = rng.integers(4, size=(1024, 8))
        target = rng.integers(6, 8, size=(32, 4, 2))
        states = rng.integers(4, size=(1024, 8, 25))
        amount = rng.integers(6, 8, size=(2, 2, 32, 4, 2, 2, 22))
        z = metrics(truth, target, {"states": states, "amount": amount})
        provider = np.arange(1024)[:, None] // 32
        goal = target[provider, truth]
        for m, register, policy in ((0, 1, 18), (1, 0, 24), (1, 1, 6), (0, 0, 0)):
            action = amount[m, register, provider, states[..., policy]]
            hits = (action == goal[:, :, None, :, None]).all(3)
            counts = hits.reshape(32, -1, 22).sum(axis=1)
            np.testing.assert_array_equal(z["byPair"][m, register, :, policy], counts)

    def test_language_strata_and_independent_gates(self):
        truth, target, h = fixture()
        a = h["amount"]
        # Change all plain predictions and make only model one tie the off arm.
        a[:, 0] = 6
        a[1, 1, ..., 2] = a[1, 1, ..., 0]
        a[0, 1, ..., 8:] = 6
        a[0, 1, :16, ..., 8] = a[0, 1, :16, ..., 0]
        z = metrics(truth, target, h)
        np.testing.assert_array_equal(z["improved"], True)
        np.testing.assert_array_equal(z["internal"], [True, False])
        np.testing.assert_array_equal(z["interval"][0, 5], 0.375)

    def test_thresholds_and_uncertainty(self):
        truth, target, h = fixture()
        states = h["states"].reshape(32, 256, 25)
        for col, count in ((12, 8), (6, 2)):
            states[..., col] = states[..., 18]
            states[:, :count, col] ^= 1
        np.testing.assert_array_equal(metrics(truth, target, h)["improved"], True)
        for col, row in ((12, 7), (6, 1)):
            states[:, row, col] ^= 1
            np.testing.assert_array_equal(metrics(truth, target, h)["improved"], False)
            states[:, row, col] ^= 1
        states[..., 12] = states[..., 18]
        states[0, :, 12] ^= 1
        z = metrics(truth, target, h)
        self.assertGreater(z["delta"][0, 0], 0.03)
        self.assertEqual(z["interval"][0, 0, 0], 0)
        np.testing.assert_array_equal(z["improved"], False)

    def test_invalid_state(self):
        truth, target, h = fixture()
        h["states"][0, 0, 0] = -1
        with self.assertRaisesRegex(ValueError, "states"):
            metrics(truth, target, h)
