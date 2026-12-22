"""Synthetic panels for bilingual pairing, near/far counts and comparison gates."""

import unittest

import numpy as np
from rtm_repair_memotwin_metrics import metrics


def fixture():
    rng = np.random.default_rng(422)
    index = rng.permutation(128)
    return np.zeros((128, 13), bool), index // 8, index % 8 < 2


class TestTwinMetrics(unittest.TestCase):
    def test_paired_draws_and_reselected_comparator(self):
        success, group, near = fixture()
        rng = np.random.default_rng(677)
        success[:, :7] = rng.random((128, 7)) < np.linspace(0.85, 0.45, 7)
        success[:, 7] = group % 8 < 4
        success[:, 12] = group % 8 >= 4
        result = metrics(success, group, near)
        self.assertEqual(
            set(result),
            {"counts", "nearCounts", "delta", "interval", "improved", "internal"},
        )
        self.assertEqual(result["counts"].dtype, np.int64)
        self.assertEqual(result["nearCounts"].shape, (2, 13))
        self.assertEqual(result["interval"].shape, (7, 2))
        np.testing.assert_array_equal(result["counts"], success.sum(axis=0))
        np.testing.assert_array_equal(
            result["nearCounts"][0], success[near].sum(axis=0)
        )
        np.testing.assert_array_equal(
            result["nearCounts"][1], success[~near].sum(axis=0)
        )
        # Independent reference weights each request by the frequency of its
        # family, retaining both translations in the same resampling draw.
        draws = np.random.default_rng(833204).integers(8, size=(4096, 8))
        w = (draws[:, :, None] == (group % 8)).sum(axis=1)
        rates = np.vstack((success.mean(0), w @ success / 128))
        gaps = rates[:, :1] - rates[:, 1:]
        expected = np.column_stack((gaps[:, :6], gaps[:, 6:].min(axis=1)))
        np.testing.assert_array_equal(result["delta"], expected[0])
        np.testing.assert_allclose(
            result["interval"], np.percentile(expected[1:], [2.5, 97.5], axis=0).T
        )
        self.assertLess(result["interval"][6, 0], np.quantile(gaps[1:, 6], 0.025))

    def test_required_controls_and_hard_reader(self):
        success, group, near = fixture()
        success[:, :2] = True
        out = metrics(success, group, near)
        self.assertTrue(out["improved"])
        self.assertTrue(out["internal"])
        self.assertEqual(out["delta"][0], 0)
        np.testing.assert_array_equal(out["nearCounts"][:, 0], [32, 96])
        for j in range(2, 13):
            modified = success.copy()
            modified[:, j] = True
            out = metrics(modified, group, near)
            with self.subTest(control=j):
                self.assertEqual(out["improved"], j >= 6)
                self.assertFalse(out["internal"])

    def test_requires_strictly_positive_lower_limit(self):
        success, group, near = fixture()
        success[group % 8 == 0, 0] = True
        out = metrics(success, group, near)
        np.testing.assert_array_equal(out["delta"], 0.125)
        np.testing.assert_array_equal(out["interval"][:, 0], 0)
        self.assertFalse(out["improved"])
        self.assertFalse(out["internal"])

    def test_invalid_inputs_and_near_allocation(self):
        success, group, near = fixture()
        skew = near.copy()
        skew[np.flatnonzero((group == 0) & near)[0]] = False
        skew[np.flatnonzero((group == 8) & ~near)[0]] = True
        for args in (
            (success.astype(int), group, near),
            (success[:, :12], group, near),
            (success, group % 8, near),
            (success, group + 1, near),
            (success, group.astype(float), near),
            (success, group, skew),
            (success, group, near.astype(int)),
            (success, group, near[:127]),
        ):
            with self.assertRaises(ValueError):
                metrics(*args)
