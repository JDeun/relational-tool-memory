"""Synthetic R7182 tests for thresholds, bounds and recomputed controls."""

import unittest

import numpy as np
from rtm_repair_querylimit_counts import totals


class QueryLimitCounts(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7182)
        self.index = self.rng.permutation(
            np.repeat(list(np.ndindex(8, 2, 2)), 4, axis=0)
        )
        self.truth = 1 - 2 * self.index[:, 2]
        self.choice = np.zeros((2, 50, 128), dtype=np.int8)
        self.u = np.zeros(128)
        self.active = np.ones((2, 128), dtype=bool)
        self.passed = np.ones(2, dtype=bool)

    def report(self):
        return totals(self.choice, self.u, self.active, self.index, self.passed)

    def test_random_panel_and_oracle_controls(self):
        self.choice[:] = self.rng.integers(-1, 2, size=self.choice.shape)
        self.u[:] = self.rng.uniform(-1, 1, 128)
        self.active[:] = self.rng.random((2, 128)) > 0.4
        self.choice[:, 7][~self.active] = self.choice[:, 8][~self.active]
        result = self.report()
        self.assertEqual(
            set(result),
            {
                "mean",
                "delta",
                "leave",
                "accepted",
                "both",
                "upper",
                "boundGap",
                "boundLeave",
            },
        )
        scores = np.where(self.choice == 0, 0.5, self.choice == self.truth)
        for model, hits in enumerate(scores):
            sweep = np.array(
                [
                    [hits[7 if abs(u) <= t else 8, j] for j, u in enumerate(self.u)]
                    for t in np.linspace(0, 1, 9)
                ]
            )
            bounds = np.array(
                [
                    hits[[8, 7]].max(0),
                    hits[[8, 7, 4, 5]].max(0),
                    hits[[8, 7, 4, 5, 6]].max(0),
                    np.where(self.active[model], 1, hits[8]),
                ]
            )
            np.testing.assert_array_equal(result["mean"][model], sweep.mean(1))
            np.testing.assert_array_equal(result["upper"][model], bounds.mean(1))
            for omitted in range(-1, 8):
                keep = self.index[:, 0] != omitted
                totals_by_reader = hits[:, keep].mean(1)
                direct = max(totals_by_reader[r] for r in [0, 1, *range(9, 50)])
                baseline = np.array([totals_by_reader[8], totals_by_reader[7], direct])
                actual = result["delta"] if omitted < 0 else result["leave"][omitted]
                actual_bound = (
                    result["boundGap"] if omitted < 0 else result["boundLeave"][omitted]
                )
                np.testing.assert_allclose(
                    actual[model], sweep[4, keep].mean() - baseline, atol=1e-15
                )
                np.testing.assert_allclose(
                    actual_bound[model], bounds[:, keep].mean(1) - direct, atol=1e-15
                )

    def test_inclusive_threshold_and_half_credit(self):
        self.choice[:, 7] = self.truth
        self.u.fill(1)
        # For each threshold below 1 include exact signed values and the next float outside.
        for j in range(8):
            self.u[j * 3 : j * 3 + 3] = [j / 8, -j / 8, -np.nextafter(j / 8, 1)]
        result = self.report()
        expected = 0.5 + np.r_[2 + 3 * np.arange(8), 128] / 256
        np.testing.assert_array_equal(result["mean"], np.stack((expected, expected)))
        self.assertEqual(result["delta"][0, 0], 14 / 256)
        self.assertEqual(result["delta"][0, 1], -114 / 256)

    def test_fourth_bound_restricts_only_inactive_tickets(self):
        self.choice[:, 7:9] = -self.truth
        self.choice[:, 5] = self.truth
        self.active[0] = False
        self.active[1, :64] = False
        result = self.report()
        np.testing.assert_array_equal(result["upper"], [[0, 1, 1, 0], [0, 1, 1, 0.5]])

    def test_thresholds_omissions_and_restoration(self):
        rows = np.stack([np.flatnonzero(self.index[:, 0] == g) for g in range(8)])
        self.u[rows[:, 0]] = 1
        self.choice[:, 8, rows[:, 0]] = self.truth[rows[:, 0]]
        selected = rows[:3, 1]
        self.choice[:, 7, selected] = self.truth[selected]
        np.testing.assert_array_equal(self.report()["both"], True)
        self.choice[1, 7, selected[0]] = 0
        np.testing.assert_array_equal(
            self.report()["accepted"], [[True] * 3, [False, True, True]]
        )
        self.choice[1, 7, selected[0]] = self.truth[selected[0]]
        self.passed[1] = False
        np.testing.assert_array_equal(
            self.report()["accepted"], [[True] * 3, [False] * 3]
        )
        self.passed[1] = True
        # Each direct control misses a different operation, so re-selection
        # erases the improvement when either of those operations is omitted.
        primary = np.where(self.u <= 0.5, self.choice[:, 7], self.choice[:, 8])
        for reader, g in ((1, 5), (49, 7)):
            self.choice[:, reader] = np.where(
                self.index[:, 0] == g, -self.truth, primary
            )
        result = self.report()
        np.testing.assert_array_equal(result["leave"][[5, 7], :, 2], 0)
        np.testing.assert_array_equal(result["boundLeave"][[5, 7], :, 0], 0)
        np.testing.assert_array_equal(result["both"], [True, True, False])

    def test_invalid_inputs(self):
        self.choice.flat[0] = 2
        with self.assertRaises(ValueError):
            self.report()
        self.choice.fill(0)
        self.u[0] = np.inf
        with self.assertRaises(ValueError):
            self.report()
        self.u[0] = 0
        self.active = self.active.astype(int)
        with self.assertRaises(ValueError):
            self.report()
