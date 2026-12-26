"""Synthetic complete-observation and paired temporal tests for R8120."""

import unittest

import numpy as np
from rtm_repair_memodriftjoint_metrics import evaluate


def fixture():
    target = np.tile([[6, 6], [6, 7], [7, 6], [7, 7]], (32, 1, 1))
    truth = np.indices((128, 24)).sum(0) % 4
    paths = np.zeros((2, 128, 24, 4), int)
    paths[0, ..., 3] = truth ^ 3
    paths[1, ..., 3] = truth
    table = np.broadcast_to(13 - target[None, ..., None], (2, 32, 4, 2, 27)).copy()
    table[..., 19] = target
    # Each control family changes its winning method between resamples.
    for left, right, n in ((20, 24, 10), (21, 25, 8), (9, 18, 6)):
        table[:, n:, :, :, left] = target[n:]
        table[:, :-n, :, :, right] = target[:-n]
    # The removal controls need a positive point gap, not a positive bound.
    for method in (22, 26):
        table[:, 1:, :, :, method] = target[1:]
    return target, truth, paths, table


class TestJointMetrics(unittest.TestCase):
    def test_pairing_and_reselection(self):
        z = evaluate(*fixture())
        np.testing.assert_array_equal(z["counts"][:, 19], 32)
        np.testing.assert_array_equal(z["rate"][:, 0, 19], 0)
        np.testing.assert_array_equal(z["rate"][:, 1, 19], 1)
        np.testing.assert_array_equal(
            z["delta"], np.tile([1, 1, 10 / 32, 8 / 32, 6 / 32, 1 / 32, 1 / 32], (2, 1))
        )
        draw = np.random.default_rng(811902).integers(32, size=(4096, 32))
        for i, n in enumerate((10, 8, 6), 2):
            expected = np.minimum((draw < n).sum(1), (draw >= 32 - n).sum(1)) / 32
            np.testing.assert_array_equal(
                z["interval"][:, i],
                np.tile(np.percentile(expected, [2.5, 97.5]), (2, 1)),
            )
        np.testing.assert_array_equal(z["interval"][:, 5:, 0], 0)
        np.testing.assert_array_equal(z["improved"], True)
        np.testing.assert_array_equal(z["internal"], True)

    def test_two_requests_and_active_only(self):
        target, truth, paths, table = fixture()
        # A single wrong quantity spoils all-eight completion, but only
        # the occurrences of that state are wrong in the temporal score.
        table[0, 0, 1, 0, 19] = 7
        paths[1, 4, 0, 3] = truth[4, 0] ^ 2
        ref = evaluate(target, truth, paths, table)
        np.testing.assert_array_equal(ref["counts"][:, 19], [31, 32])
        np.testing.assert_allclose(ref["rate"][:, 1, 19], 1 - np.array([25, 1]) / 3072)
        paths[0] = 3
        paths[1, :, :, :3] = 1
        changed = evaluate(target, truth, paths, table)
        self.assertFalse(np.array_equal(ref["rate"][:, 0], changed["rate"][:, 0]))
        for k in ("counts", "delta", "interval", "improved", "internal"):
            np.testing.assert_array_equal(ref[k], changed[k])

    def test_primary_and_internal_gates(self):
        target, truth, paths, table = fixture()
        table[0, 1:, :, :, 8] = target[1:]
        table[1, 1:, :, :, 17] = target[1:]
        z = evaluate(target, truth, paths, table)
        self.assertGreater(z["delta"][0, 1], 0.03)
        self.assertEqual(z["interval"][0, 1, 0], 0)
        self.assertGreater(z["delta"][1, 4], 0.02)
        self.assertEqual(z["interval"][1, 4, 0], 0)
        np.testing.assert_array_equal(z["improved"], [False, True])
        np.testing.assert_array_equal(z["internal"], False)

    def test_small_consistent_gains(self):
        target, truth, paths, table = fixture()
        truth.fill(0)
        truth[::4, :2] = 1
        paths[1, ..., 3] = truth
        table[0, ..., 0] = target
        table[0, :, 1, 1, 0] = 6
        table[1, ..., 22] = target
        z = evaluate(target, truth, paths, table)
        self.assertGreater(z["interval"][0, 0, 0], 0)
        self.assertLess(z["delta"][0, 0], 0.03)
        np.testing.assert_array_equal(z["improved"], [False, True])
        np.testing.assert_array_equal(z["internal"], False)

    def test_invalid_arrays(self):
        for i in range(4):
            args = fixture()
            args[i].flat[-1] = -1
            with self.subTest(field=i), self.assertRaises(ValueError):
                evaluate(*args)
