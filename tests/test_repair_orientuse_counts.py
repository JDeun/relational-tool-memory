"""Synthetic checks of the two comparator sets and exact acceptance criteria."""

import unittest

import numpy as np
from rtm_repair_noisyaudit_counts import totals as prior
from rtm_repair_orientuse_counts import totals


class OrientUseCountsTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(713101)
        self.index = self.rng.permutation(
            np.repeat(list(np.ndindex(8, 2, 2)), 4, axis=0)
        )
        self.truth = 1 - 2 * self.index[:, 2]
        self.decision = np.zeros((2, 4, 2, 2, 11, 23, 128), np.int8)
        self.state = np.zeros((4, 2, 2, 11, 16), np.int8)
        self.passed = np.ones(2, bool)

    def evaluate(self, width=23):
        return totals(
            self.decision[..., :width, :], self.state, self.index, self.passed
        )

    def test_exact_threshold_and_restoration(self):
        # 10% world mass, 80% correct reply, 32 formerly tied tickets.
        rows = np.flatnonzero((self.index[:, 1:] == 0).all(1))
        self.decision[:, 1, :, 0, 10, 0, rows] = 1
        # The two additional internal policies are not among the old controls.
        self.decision[..., 8:10, 0, :] = self.truth
        for readers in (18, 23):
            report = self.evaluate(readers)
            np.testing.assert_array_equal(report["delta"][0, 2], 0.01)
            np.testing.assert_array_equal(report["both"], [True, True])
        self.decision[0, 1, 1, 0, 10, 0, rows[0]] = 0
        self.passed[1] = False
        self.assertFalse(self.evaluate()["accepted"].any())

    def test_external_includes_current_policy_and_new_readers(self):
        self.decision[..., 10, 0, :] = self.truth
        self.decision[..., 10, 22, :] = self.truth
        self.decision[..., 9, 17, :] = self.truth * (self.index[:, 1] == 0)
        short = self.evaluate(18)
        long = self.evaluate(23)
        np.testing.assert_array_equal(short["delta"][0, 2], [[0.5, 0.25]] * 2)
        np.testing.assert_array_equal(long["delta"][0, 2], [[0.5, 0]] * 2)
        np.testing.assert_array_equal(long["both"], [True, False])

    def test_reselect_after_group_removal(self):
        g, lng, _ = self.index.T
        self.decision[..., 10, 0, :] = self.truth * (g == 0)
        self.decision[..., 7, 0, :] = self.truth * ((g == 1) & (lng == 0))
        self.decision[..., 2, 0, :] = self.truth * ((g == 0) & (lng == 1))
        self.decision[..., 8, 12, :] = self.truth * ((g == 0) & (lng == 0))
        self.decision[..., 6, 1, :] = self.truth * ((g == 2) & (lng == 0))
        got = self.evaluate()
        np.testing.assert_array_equal(got["delta"][0, 2], 1 / 32)
        np.testing.assert_allclose(got["leave"][0, 0, 2], -1 / 28)
        self.assertFalse(got["accepted"].any())

    def test_original_mixtures_and_quality(self):
        self.decision[:] = self.rng.integers(-1, 2, self.decision.shape)
        self.state[:] = self.rng.integers(0, 9, self.state.shape)
        report = self.evaluate()
        ref = prior(
            self.decision[..., :8, :18, :],
            self.state[..., :8, :],
            self.index,
            self.passed,
        )
        for k in ("mean", "world"):
            np.testing.assert_array_equal(report[k][..., :8, :18], ref[k])
        np.testing.assert_array_equal(report["quality"][..., :8, :], ref["quality"])
        np.testing.assert_allclose(report["quality"].sum(-1), 1)
        self.assertEqual(report["mean"].shape, (5, 5, 2, 11, 23))
        self.assertEqual(report["world"].shape, (2, 4, 2, 11, 23))
        self.assertEqual(report["delta"].shape, (5, 5, 2, 2))
        self.assertEqual(report["leave"].shape, (8, 5, 5, 2, 2))
        self.assertEqual(report["accepted"].shape, (2, 2))

    def test_invalid_layout(self):
        with self.assertRaises(ValueError):
            self.evaluate(19)
        for arr, value in ((self.decision, 2), (self.state, 9), (self.index, 8)):
            old = arr.flat[0]
            arr.flat[0] = value
            with self.assertRaises(ValueError):
                self.evaluate()
            arr.flat[0] = old
        self.index[0, 1] ^= 1
        with self.assertRaises(ValueError):
            self.evaluate()
