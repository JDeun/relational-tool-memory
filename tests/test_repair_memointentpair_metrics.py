"""Synthetic tests of constrained writing, matched records and correction."""

import unittest

import numpy as np
from rtm_repair_memointentpair_metrics import metrics
from test_repair_memopairwrite_metrics import fixture as earlier


def fixture():
    _, target, keys, restored, general = earlier()
    match = np.tile([0, 1, 1, 0], 384)
    # For both wordings the first eight providers of each language are
    # assigned correctly. Swapping cards changes indices, not identities.
    left = np.arange(32) % 16 < 8
    shape = (2, 2, 32, 4, 2, 2)
    valid = left[:, None, None, None]
    selected = np.broadcast_to(match[512:].reshape(shape[1:]) ^ ~valid, shape)
    goal = np.broadcast_to(target[:, :, None, :], shape)
    amount = np.broadcast_to(13 - goal[..., None], (*shape, 26)).copy()
    amount[..., 0] = amount[..., 8] = goal
    amount[..., 1] = np.where(valid, goal[..., ::-1], goal)
    amount[..., 23] = np.where(valid, goal, goal[..., ::-1])
    amount[..., 25] = amount[..., 1]
    amount[..., 7] = np.where(selected == 0, 13 - goal, goal)
    return amount, target, keys, match, selected.reshape(2, 1024), restored, general


class IntentMetrics(unittest.TestCase):
    def test_order_role_and_selection(self):
        z = metrics(*fixture())
        np.testing.assert_array_equal(z["counts"][..., 0], 32)
        np.testing.assert_array_equal(z["selectionCounts"], 16)
        np.testing.assert_array_equal(z["selectionAccuracy"], 0.5)
        np.testing.assert_array_equal(z["agreement"], 0.75)
        np.testing.assert_array_equal(z["teacherCounts"], 32)
        np.testing.assert_array_equal(z["teacherAccuracy"], 1)
        np.testing.assert_array_equal(z["equal"][0, 1, :, 23], [1, 0.5])
        np.testing.assert_array_equal(z["change"][0, 1, :, 23], [0.75, 0.75])
        np.testing.assert_array_equal(z["language"][0, 1, :, 23], [8, 8])
        np.testing.assert_array_equal(z["errors"][0, 1], [0, 0, 128])
        np.testing.assert_array_equal(z["gateRates"], 1)
        np.testing.assert_array_equal(z["internal"], True)

    def test_wrong_original_output_and_matched_record(self):
        args = fixture()
        amount = args[0]
        amount[..., 0] = amount[..., 23]
        # One conversion failure in a correctly assigned group. Opposite
        # routing can fix misassignment, but cannot repair this row.
        amount[0, 1, 0, 1, 0, 0, 0] = 13 - amount[0, 1, 0, 1, 0, 0, 0]
        selected = args[4].reshape(amount.shape[:-1])
        a = amount[..., 0]
        amount[..., 7] = np.where(selected == 0, 13 - a, a)
        z = metrics(*args)
        np.testing.assert_array_equal(z["errors"][0, 1], [128, 1, 0])
        self.assertEqual(z["teacherCounts"][0, 1], 31)
        self.assertEqual(z["teacherAccuracy"][0, 1], 511 / 512)
        self.assertEqual(z["agreement"][0, 1], 511 / 512)
        np.testing.assert_array_equal(z["corrupt"], 1)

    def test_corruption_uses_pooled_denominators(self):
        args = fixture()
        amount, selected = args[0], args[4].reshape(2, 2, -1)
        corrupted = amount[..., 7].reshape(2, 2, -1)
        for m in (0, 1):
            rows = np.flatnonzero(selected[m, 1] == m)
            corrupted[m, 1, rows[:25]] = 13 - corrupted[m, 1, rows[:25]]
        z = metrics(*args)
        self.assertEqual(z["corrupt"][0, 1, 0], 231 / 256)
        self.assertEqual(z["gateRates"][1, 1], 487 / 512)
        np.testing.assert_array_equal(z["improved"], True)
        for m in (0, 1):
            i = np.flatnonzero(selected[m, 1] == m)[25]
            corrupted[m, 1, i] = 13 - corrupted[m, 1, i]
        np.testing.assert_array_equal(metrics(*args)["improved"], False)

    def test_reselection_and_separate_gates(self):
        args = fixture()
        a = args[0]
        draw = np.random.default_rng(814302).integers(16, size=(4096, 2, 16))
        left = (draw < 8).mean((1, 2))
        interval = np.percentile(np.minimum(left, 1 - left), [2.5, 97.5])
        np.testing.assert_array_equal(
            metrics(*args)["interval"][:, 3], np.tile(interval, (2, 1))
        )
        a[0, 1, ..., 5] = a[0, 1, ..., 0]
        a[1, 1, ..., 4] = a[1, 1, ..., 0]
        z = metrics(*args)
        np.testing.assert_array_equal(z["improved"], True)
        np.testing.assert_array_equal(z["internal"], False)
        args[5][0] = False
        args[6][1] = False
        np.testing.assert_array_equal(metrics(*args)["improved"], False)

    def test_wins_threshold_and_guard(self):
        args = fixture()
        a = args[0]
        a[:, 0, ..., 2] = a[:, 0, ..., 0]
        a[:, 0, :2, ..., 0] = 13 - a[:, 0, :2, ..., 0]
        a[:, 1, 24:, ..., 0] = 13 - a[:, 1, 24:, ..., 0]
        a[:, 1, :20, ..., 2] = a[:, 1, :20, ..., 0]
        a[..., 7] = np.where(
            args[4].reshape(a.shape[:-1]) == 0, 13 - a[..., 0], a[..., 0]
        )
        z = metrics(*args)
        np.testing.assert_array_equal(z["plainGap"], -2)
        np.testing.assert_array_equal(z["improved"], True)
        a[0, 0, 2, ..., 0] = 13 - a[0, 0, 2, ..., 0]
        a[1, 1, 23, ..., 0] = 13 - a[1, 1, 23, ..., 0]
        np.testing.assert_array_equal(metrics(*args)["improved"], False)

    def test_bad_assignment(self):
        args = fixture()
        args[0][0, 1, 0, 0, 0, 0, 23] = 13 - args[0][0, 1, 0, 0, 0, 0, 23]
        with self.assertRaisesRegex(ValueError, "Direct U"):
            metrics(*args)
