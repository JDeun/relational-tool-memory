"""Synthetic two-time transfer, paired comparisons and detection diagnostics."""

import unittest

import numpy as np
from rtm_repair_memolinkuse_metrics import metrics


def fixture():
    row = np.arange(8192)
    truth = np.column_stack((row % 4, (row // 4) % 4))
    code = row % 8
    states = np.repeat(truth[:, None, :], 21, axis=1)
    states[:, 10, 1] ^= 1
    detected = np.zeros((8192, 21), bool)
    detected[:, 0] = np.isin(code, (1, 2))
    target = np.tile([[6, 6], [6, 7], [7, 6], [7, 7]], (32, 1, 1))
    target[1::2] = target[1::2, :, ::-1]
    right = np.broadcast_to(target[:, :, None], (32, 4, 2, 2))
    amount = np.broadcast_to(right[..., None], (2, 2, 32, 4, 2, 2, 26)).copy()
    # A single request error invalidates the display. Soft fails one order.
    amount[..., 0, 2:] = 13 - amount[..., 0, 2:]
    amount[..., 0, :, 2] = right[:, :, 0, :]
    amount[:, :, :, 0, :, :, 4] = right[:, 0]
    left = np.arange(32) % 16 < 8
    amount[..., 9][:, :, left] = right[left]
    amount[..., 25][:, :, ~left] = right[~left]
    return truth, target, code, {"state": states, "amount": amount, "novel": detected}


class LinkUseMetrics(unittest.TestCase):
    def test_weighted_times_and_reselection(self):
        z = metrics(*fixture())
        np.testing.assert_array_equal(z["times"].sum(axis=2), z["counts"])
        np.testing.assert_array_equal(z["times"][:, :, 0, 10, 0], 16384)
        np.testing.assert_array_equal(z["times"][:, :, 1, 10, 0], 0)
        np.testing.assert_array_equal(z["counts"][:, :, 0, 0], 32768)
        np.testing.assert_array_equal(z["byPair"][:, :, :, 0, 2], 512)
        np.testing.assert_array_equal(
            z["delta"], np.tile([0.5, 0.5, 1, 0.75, 0.5], (2, 1))
        )
        np.testing.assert_array_equal(z["internal"], True)
        draw = np.random.default_rng(815802).integers(16, size=(4096, 2, 16))
        left = (draw < 8).mean(axis=(1, 2))
        ci = np.percentile(np.minimum(left, 1 - left), [2.5, 97.5])
        np.testing.assert_array_equal(z["interval"][:, 4], np.tile(ci, (2, 1)))

    def test_detector_condition_and_unobserved_group(self):
        truth, target, code, h = fixture()
        h["state"][code == 1, 0, 1] ^= 2
        z = metrics(truth, target, code, h)
        np.testing.assert_array_equal(z["groupN"], [3072, 5120, 2048, 3072])
        np.testing.assert_array_equal(z["novelCounts"], [2048, 0, 3072])
        np.testing.assert_array_equal(z["groupHits"][0, 1, 2], [4096, 2048])
        np.testing.assert_allclose(z["groupRate"][0, 1], [1, 0.9, 0.75, 1])
        np.testing.assert_array_equal(
            z["groupHits"][:, :, :2].sum(2), z["times"][..., 0, 0]
        )
        h["novel"][:] = False
        z = metrics(truth, target, code, h)
        self.assertEqual(z["groupN"][2], 0)
        np.testing.assert_array_equal(z["groupRate"][:, :, 2], 0)

    def test_uncompressed_policy_lookup(self):
        rng = np.random.default_rng(110)
        truth, target, code, h = fixture()
        h["state"] = rng.integers(4, size=h["state"].shape)
        h["amount"] = rng.integers(6, 8, size=h["amount"].shape)
        z = metrics(truth, target, code, h)
        pair = np.arange(8192) // 256
        for m, r, policy in ((0, 0, 1), (0, 1, 0), (1, 0, 20), (1, 1, 10)):
            both = np.zeros((32, 26), int)
            for t in range(2):
                chosen = h["amount"][m, r, pair, h["state"][:, policy, t]]
                good = target[pair, truth[:, t]]
                hits = (chosen == good[:, None, :, None]).all(2)
                np.testing.assert_array_equal(
                    z["times"][m, r, t, policy], hits.sum((0, 1))
                )
                both += hits.reshape(32, -1, 26).sum(1)
            np.testing.assert_array_equal(z["byPair"][m, r, :, policy], both)

    def test_improvement_and_internal_are_separate(self):
        args = fixture()
        a = args[-1]["amount"]
        a[0, 1, ..., 23] = a[0, 1, ..., 0]
        a[1, 1, ..., 2] = a[1, 1, ..., 0]
        z = metrics(*args)
        np.testing.assert_array_equal(z["improved"], [True, False])
        np.testing.assert_array_equal(z["internal"], False)
        args = fixture()
        states = args[-1]["state"].reshape(32, 256, 21, 2)
        states[:, 26:, 10, 1] = states[:, 26:, 0, 1]
        np.testing.assert_array_equal(metrics(*args)["improved"], True)
        states[:, 25, 10, 1] = states[:, 25, 0, 1]
        np.testing.assert_array_equal(metrics(*args)["improved"], False)

    def test_cluster_uncertainty_and_bad_input(self):
        args = fixture()
        states = args[-1]["state"]
        states[:, 10] = states[:, 0]
        states[:512, 10] ^= 1
        z = metrics(*args)
        self.assertGreater(z["delta"][0, 0], 0.05)
        self.assertEqual(z["interval"][0, 0, 0], 0)
        self.assertFalse(z["improved"][0])
        states[1, 0, 1] = 4
        with self.assertRaisesRegex(ValueError, "state"):
            metrics(*args)
