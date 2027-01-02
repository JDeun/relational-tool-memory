"""Synthetic R8189 query-choice controls and paired inference."""

import unittest

import numpy as np
from rtm_repair_memofollowprobe_metrics import metrics


def fixture():
    rng = np.random.default_rng(183)
    truth = rng.integers(2, size=(8192, 2, 2)).astype(bool)
    kind = np.arange(8192) % 8
    choice = np.zeros((2, 8192, 2, 23), np.int64)
    choice[:, :, 1, 0] = 4 + 2 * (kind % 2)
    correct = np.zeros((2, 8192, 2, 2, 2, 23), bool)
    correct[..., 1, 0] = True
    correct[0, :, :, :, 0, 0] = True
    correct[1, :, 0, :, 0, 0] = True
    correct[:, :, :, 0, 1, 1] = True
    correct[:, :, 0, 0, 1, 2] = True
    correct[1, :, :, :, 1, 3] = True
    correct[..., 1, 10] = True  # Last non-direct control is not a rival.
    correct[:, :4096, :, :, 0, 11] = True
    correct[:, 4096:, :, :, 1, 22] = True
    answers = correct == truth[None, ..., None, None]
    return answers, truth, kind, choice


class FollowProbeTest(unittest.TestCase):
    def test_strategy_reselection_and_separate_gates(self):
        z = metrics(*fixture())
        np.testing.assert_array_equal(
            z["delta"], [[0, 0.5, 1, 0.75, 0.5], [0.5, 0.5, 0, 0.75, 0.5]]
        )
        np.testing.assert_array_equal(z["improved"], [False, True])
        np.testing.assert_array_equal(z["internal"], [True, False])
        draw = np.random.default_rng(818804).integers(32, size=(4096, 32))
        first = (draw < 16).mean(axis=1)
        ci = np.percentile(np.minimum(first, 1 - first), [2.5, 97.5])
        np.testing.assert_array_equal(z["interval"][:, 4], np.tile(ci, (2, 1)))
        np.testing.assert_array_equal(z["times"].sum(1), z["counts"])
        np.testing.assert_array_equal(z["rate"], z["counts"] / 32768)
        np.testing.assert_array_equal(z["kindN"], 1024)
        np.testing.assert_array_equal(z["byKind"][1, :, 0], 2048)
        np.testing.assert_array_equal(z["byKind"][1, :, 1], 4096)
        np.testing.assert_array_equal(z["usage"][:, 0, 0], 8192)
        np.testing.assert_array_equal(z["usage"][:, 1, [4, 6]], 4096)

    def test_saved_and_lost_at_each_time(self):
        args = fixture()
        a = args[0]
        a[0, :13, 0, 1, 1, 0] ^= True
        a[0, :7, 1, 0, 0, 0] ^= True
        z = metrics(*args)
        np.testing.assert_array_equal(z["saved"], [[0, 7], [0, 16384]])
        np.testing.assert_array_equal(z["lost"], [[13, 0], [0, 0]])
        np.testing.assert_array_equal(
            z["saved"] - z["lost"], z["times"][:, :, 1, 0] - z["times"][:, :, 0, 0]
        )

    def test_thresholds_and_zero_lower_limit(self):
        args = fixture()
        a = args[0]
        spread = np.arange(8192).reshape(32, 256).T.ravel()
        a[0, spread[:164], 0, 0, 0, 0] ^= True
        a[1, spread[:328], 0, 0, 1, 3] ^= True
        z = metrics(*args)
        self.assertTrue(z["improved"][0])
        self.assertTrue(z["internal"][1])
        a[0, spread[163], 0, 0, 0, 0] ^= True
        a[1, spread[327], 0, 0, 1, 3] ^= True
        z = metrics(*args)
        self.assertFalse(z["improved"][0])
        self.assertFalse(z["internal"][1])
        a[0, :, :, :, 0, 0] = args[1]
        a[0, :256, 0, 0, 0, 0] ^= True
        z = metrics(*args)
        self.assertGreater(z["delta"][0, 0], 0.005)
        self.assertEqual(z["interval"][0, 0, 0], 0)
        self.assertFalse(z["improved"][0])

    def test_invalid_last_probe_or_condition(self):
        a, truth, kind, choice = fixture()
        with self.assertRaisesRegex(ValueError, "kind"):
            metrics(a, truth, kind + 1, choice)
        choice[0, 0, 1, 0] = 3
        with self.assertRaisesRegex(ValueError, "choice"):
            metrics(a, truth, kind, choice)
