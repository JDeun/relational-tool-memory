"""Synthetic paired-language outcomes under a 25 percent report error law."""

import unittest

import numpy as np
from rtm_repair_memotwinaudit_metrics import metrics


def fixture():
    return np.zeros((128, 2, 10), bool), np.random.default_rng(807).permutation(
        128
    ) // 8


class TestTwinAuditMetrics(unittest.TestCase):
    def test_weighted_wins_and_direct_tie(self):
        s, group = fixture()
        s[:, 0, 0] = True
        s[:, 1, 1] = True
        s[:, :, 2] = (group < 8)[:, None]
        s[:, 0, 9] = True
        result = metrics(s, group)
        self.assertEqual(
            set(result),
            {"counts", "expected", "delta", "interval", "improved", "internal"},
        )
        expected = np.zeros(10)
        expected[[0, 1, 2, 9]] = [0.75, 0.25, 0.5, 0.75]
        np.testing.assert_array_equal(result["counts"], s.sum(0))
        np.testing.assert_array_equal(result["expected"], expected)
        np.testing.assert_array_equal(result["delta"], [0.25, 0])
        np.testing.assert_array_equal(result["interval"], [[0.25, 0.25], [0, 0]])
        self.assertTrue(result["improved"])
        self.assertFalse(result["internal"])

    def test_reselects_internal_and_direct_in_each_draw(self):
        s, group = fixture()
        rng = np.random.default_rng(8787)
        s[:, :, 0] = rng.random((128, 2)) < 0.85
        s[:, :, 1] = (group % 8 < 4)[:, None]
        s[:, :, 3] = ~s[:, :, 1]
        s[:, :, 4] = (group % 2 == 0)[:, None]
        s[:, :, 8] = ~s[:, :, 4]
        draws = np.random.default_rng(834704).integers(8, size=(4096, 8))
        occurrences = (draws[:, :, None] == group % 8).sum(axis=1)
        # Independent check at the request level, taking the minimum
        # candidate lead among all comparators in each family bootstrap.
        request = 0.75 * s[:, 0] + 0.25 * s[:, 1]
        rates = np.vstack((request.mean(axis=0), occurrences @ request / 128))
        leads = rates[:, :1] - rates[:, 1:]
        gaps = np.column_stack((leads[:, :3].min(1), leads[:, 3:].min(1)))
        out = metrics(s, group)
        np.testing.assert_array_equal(out["delta"], gaps[0])
        np.testing.assert_allclose(
            out["interval"], np.percentile(gaps[1:], (2.5, 97.5), axis=0).T
        )
        for k, fixed in enumerate((0, 3)):
            self.assertFalse(
                np.allclose(
                    out["interval"][k], np.quantile(leads[1:, fixed], (0.025, 0.975))
                )
            )

    def test_internal_requires_both_comparisons(self):
        s, group = fixture()
        s[:, :, 0] = True
        self.assertTrue(metrics(s, group)["internal"])
        for j in range(1, 10):
            with self.subTest(control=j):
                s[:, :, j] = True
                out = metrics(s, group)
                self.assertEqual(out["improved"], j >= 4)
                self.assertFalse(out["internal"])
                s[:, :, j] = False

    def test_distinct_point_and_interval_requirements(self):
        s, group = fixture()
        # One flipped-report advantage per family gives a positive but
        # insufficient lead of 8/512. Two per family exceed two points.
        for n in (1, 2):
            for family in range(8):
                s[np.flatnonzero(group % 8 == family)[:n], 1, 0] = True
            out = metrics(s, group)
            self.assertGreater(out["interval"][0, 0], 0)
            self.assertEqual(out["internal"], n == 2)
        s[:] = False
        s[group % 8 == 2, :, 0] = True
        out = metrics(s, group)
        np.testing.assert_array_equal(out["delta"], 0.125)
        np.testing.assert_array_equal(out["interval"][:, 0], 0)
        self.assertFalse(out["improved"])

    def test_invalid_input(self):
        s, group = fixture()
        for a, g in (
            (s.astype(int), group),
            (s[:, 0], group),
            (s[:, :, :9], group),
            (s, group.astype(float)),
            (s, group % 8),
            (s, group + 1),
        ):
            with self.assertRaises(ValueError):
                metrics(a, g)
