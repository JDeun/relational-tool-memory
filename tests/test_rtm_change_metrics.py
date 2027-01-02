import math
import unittest

import numpy as np
from rtm_change_metrics import paired_stats, path_stats


class PathMetrics(unittest.TestCase):
    def test_no_change_ties_and_tail_boundary(self):
        p = np.tile([0.75, 0.75, 0.25], (162, 1))
        a = np.arange(162) % 2
        a[159:161] = 2
        row = path_stats(p, a)
        self.assertEqual(
            row,
            {
                "regret": 1,
                "changed": 0,
                "lag": 0,
                "missed": 0,
                "switch_loss": 0,
                "stable": 0,
                "stable_loss": 0,
                "tail": 0.5,
                "optimal": 160,
            },
        )
        self.assertTrue(all(type(v) in (int, float) for v in row.values()))

    def test_last_valid_window_and_censored_miss(self):
        p = np.repeat(
            [
                [0.875, 0.125, 0.125],
                [0.125, 0.875, 0.125],
                [0.125, 0.625, 0.125],
                [0.625, 0.125, 0.125],
            ],
            30,
            axis=0,
        )
        a = np.zeros(120, dtype=int)
        a[50:60] = 1
        a[51] = 0  # The first passing window starts at offset 20.
        a[85:112] = 1  # The second switch only passes at offset 21.
        self.assertEqual(
            path_stats(p, a),
            {
                "regret": 39.25,
                "changed": 2,
                "lag": 45,
                "missed": 1,
                "switch_loss": 26.75,
                "stable": 1,
                "stable_loss": 12.5,
                "tail": 0,
                "optimal": 52,
            },
        )

    def test_partial_overlaps_do_not_count_as_transitions(self):
        p = np.repeat(
            [[1, 1, 0], [0, 1, 1], [0, 0.75, 0.75], [1, 0, 0]],
            30,
            axis=0,
        )
        a = np.zeros(120, dtype=int)
        row = path_stats(p, a)
        self.assertEqual(row["stable"], 1)
        self.assertEqual(row["stable_loss"], 18.75)
        self.assertEqual(row["changed"], 1)
        self.assertEqual(row["lag"], 0)
        self.assertEqual(row["switch_loss"], 0)
        self.assertEqual(row["regret"], 52.5)
        self.assertEqual(row["optimal"], 60)

    def test_malformed(self):
        p = np.zeros((120, 3))
        a = np.ones(120, dtype=int)
        for q in (p[:, :2], p.ravel(), p + 1.1, p - 0.1, p + np.nan, p + np.inf):
            with self.assertRaises(ValueError):
                path_stats(q, a)
        for b in (a[:-1], a[:, None], a.astype(float), a.astype(bool), -a, a + 2):
            with self.assertRaises(ValueError):
                path_stats(p, b)
        p[30:59, 0] = 1
        with self.assertRaises(ValueError):
            path_stats(p, a)


class PairedMetrics(unittest.TestCase):
    def test_path_resampling_and_leave_one_out(self):
        delta = [1, 1, -4, 2, 8, -1, 8, 4]
        out = paired_stats(delta, 31)
        self.assertEqual(out["mean"], sum(delta) / len(delta))
        self.assertEqual(
            out["worst"],
            min(
                sum(delta[:j] + delta[j + 1 :]) / (len(delta) - 1)
                for j in range(len(delta))
            ),
        )
        rng = np.random.default_rng(31)
        draws = rng.integers(len(delta), size=(4000, len(delta)))
        means = sorted(sum(delta[i] for i in row) / len(row) for row in draws)
        for field, q in (("low", 0.025), ("high", 0.975)):
            j = 3999 * q
            lo = math.floor(j)
            self.assertAlmostEqual(
                out[field], means[lo] + (j - lo) * (means[lo + 1] - means[lo])
            )
        self.assertTrue(all(type(v) is float for v in out.values()))

    def test_constant_difference_and_invalid_inputs(self):
        self.assertEqual(
            paired_stats([-1, -1], 7),
            dict.fromkeys(("mean", "low", "high", "worst"), -1),
        )
        for x in ([], [0], [[1, 2]], [1, np.nan], [np.inf, 1], [1, 2j]):
            with self.assertRaises(ValueError):
                paired_stats(x, 3)
