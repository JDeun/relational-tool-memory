"""R7344. Synthetic error branches, retained groups, and adoption boundaries."""

import unittest

import numpy as np
from rtm_repair_ruleprobe_counts import _decisions, reduce_votes


class RuleProbeCounts(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7344)
        self.index = np.repeat(list(np.ndindex(8, 2, 2)), 4, axis=0)
        rng.shuffle(self.index)
        self.target = 1 - 2 * self.index[:, 2]
        self.raw = np.zeros((2, 4, 2, 128, 251), np.int8)
        self.passed = np.ones(2, bool)

    def tally(self):
        return reduce_votes(self.index, self.raw, self.passed)

    def test_branch_weights_and_shuffled_tools(self):
        for w, b in np.ndindex(4, 2):
            method = 20 + 2 * w + b
            self.raw[0, ..., method] = -self.target
            self.raw[0, w, b, :, method] = self.target
        self.raw[1, ..., 250] = np.where(self.index[:, 0] == 6, self.target, 0)
        result = self.tally()
        self.assertEqual(result["groups"].shape, (2, 4, 8, 251))
        self.assertEqual(result["correct"].shape, (2, 2, 251))
        for e, p in enumerate((0.25, 0.5, 0.7, 0.95)):
            for w, b in np.ndindex(4, 2):
                weight = (p if not w else (1 - p) / 3) * (0.2 if b else 0.8)
                method = 20 + 2 * w + b
                np.testing.assert_allclose(result["groups"][0, e, :, method], weight)
                self.assertEqual(result["correct"][0, b, method], 0 if w else 128)
                self.assertEqual(result["correct"][0, 1 - b, method], 0)
        np.testing.assert_allclose(result["groups"][1, :, 6, 250], 1)
        np.testing.assert_allclose(result["groups"][1, :, 5, 250], 0.5)
        np.testing.assert_array_equal(result["correct"][1, :, 250], 72)

    def test_grid_gain_selected_after_averaging_and_reselected_each_time(self):
        self.raw[..., 5] = self.target
        # Grid one splits the operations in half. Each gain has credit 1/2
        # overall and 4/7 when a group favoring the other gain is omitted.
        first = np.where(self.index[:, 0] < 4, self.target, -self.target)
        self.raw[..., 6] = first
        self.raw[..., 86] = -first
        # Grid two splits the history states. The mean clean prior is 0.6.
        self.raw[..., 87] = -self.target
        self.raw[:, 0, ..., 87] = self.target
        self.raw[..., 167] = -self.raw[..., 87]
        # A grid-three gain ties the intervention if tool zero is excluded.
        self.raw[..., 248] = np.where(self.index[:, 0] == 0, 0, self.target)
        result = self.tally()
        gaps = result["gaps"]
        self.assertEqual(gaps.shape, (2, 9, 8))
        np.testing.assert_allclose(gaps[:, 0, 3], 0.5)
        np.testing.assert_allclose(gaps[:, 1:, 3], 3 / 7)
        np.testing.assert_allclose(gaps[..., 4], 0.4)
        np.testing.assert_allclose(gaps[:, 0, 5], 1 / 16)
        np.testing.assert_allclose(gaps[:, 1, 5], 0)
        np.testing.assert_allclose(gaps[:, 2:, 5], 1 / 14)
        expected = np.ones((2, 8), bool)
        expected[:, 5] = False
        np.testing.assert_array_equal(result["internal"], expected)

    def test_physical_check_and_strict_omission(self):
        self.raw[..., 5] = self.target
        self.raw[..., 3] = np.where(self.index[:, 0] == 7, 0, self.target)
        self.passed[1] = False
        result = self.tally()
        np.testing.assert_array_equal(result["trust"], [[False, True], [False, False]])
        np.testing.assert_array_equal(result["internal"][0], True)
        np.testing.assert_array_equal(result["internal"][1], False)

    def test_inclusive_thresholds_and_worst_environment(self):
        groups = np.full((2, 4, 8, 251), 0.74)
        groups[..., 0] = 0.72
        groups[..., 5] = 0.75
        groups[:, 0, :, 4] = 0.76
        groups[:, 1, :, 4] = 0.72
        result = _decisions(groups, self.passed)
        self.assertTrue(result["trust"].all() and result["internal"].all())
        groups[0, 0, :, 4] += 1e-8
        groups[0, 1, :, 4] -= 1e-8
        groups[1, ..., 0] += 1e-8
        groups[1, ..., 250] += 1e-8
        result = _decisions(groups, self.passed)
        np.testing.assert_array_equal(result["trust"], [[True, False], [True, True]])
        np.testing.assert_array_equal(result["internal"][1, [0, -1]], False)
        self.assertTrue(result["internal"][1, 1:-1].all())

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            reduce_votes(self.index, self.raw[..., :-1], self.passed)
        with self.assertRaises(ValueError):
            reduce_votes(self.index, self.raw, [0, 1])
        self.raw.flat[0] = 2
        with self.assertRaises(ValueError):
            self.tally()
        self.raw.flat[0] = 1
        self.index[0, 2] = 2
        with self.assertRaises(ValueError):
            self.tally()
