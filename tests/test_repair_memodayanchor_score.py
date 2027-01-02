"""Synthetic policy reversals with known family and order effects."""

import unittest

import numpy as np
from rtm_repair_memodayanchor_score import _rows, grade


def _example():
    canonical = [f"notice {i}" for i in range(256)]
    displayed = np.random.default_rng(852503).permutation(canonical)
    rows = _rows(displayed, canonical)
    original = np.array([int(s.split()[-1]) for s in displayed])
    policy = ((original % 4) // 2) ^ (original % 2)
    days = np.arange(32) % 8
    candidates = np.stack((days, (days + 3) % 8), axis=1)
    target = candidates[:, policy].T
    pred = np.broadcast_to((target + 1) % 8, (3, 2, 3, 13, 256, 32)).copy()
    pred[:, :, :, 0] = target
    return pred, candidates, rows, target


class AnchorScoreTest(unittest.TestCase):
    def test_shared_targets_and_language_rates(self):
        pred, candidates, rows, target = _example()
        pred[0, :, :, 0] = candidates[:, 0]
        ko = rows[:, 1].ravel()
        pred[1, 0, :, 0][:, ko] = (target[ko] + 1) % 8
        pred[2, 1, :, 10] = target
        out = grade(pred, candidates, rows)
        np.testing.assert_array_equal(out["target"], target)
        np.testing.assert_array_equal(out["counts"][0, 0, 0, :, 0], [0, 4096, 4096, 0])
        np.testing.assert_allclose(out["rate"][0, 0, :, 0], [0, 0.5, 1, 0])
        np.testing.assert_array_equal(out["byLang"][1, 0, :, 0, 0], [1, 0])
        np.testing.assert_array_equal(out["pathDelta"][0], [[1, 0.5], [0.5, 0.5]])
        np.testing.assert_array_equal(out["improved"], [True, True])
        np.testing.assert_array_equal(out["additional"], [True, False])
        np.testing.assert_array_equal(out["internal"][2], [True, False])

    def test_matched_crossed_resampling_and_reselection(self):
        pred, candidates, rows, target = _example()
        family = rows[:16].ravel()
        # Contrast fails only when both the family and order are in the first half.
        pred[0, :, :, 0] = (target + 1) % 8
        pred[2, 0, :, 0][:, family, :16] = (target[family, :16] + 1) % 8
        # Under model 1 the two strongest direct controls win complementary axes.
        pred[2, 1, :, 2][:, family] = target[family]
        pred[2, 1, :, 8, :, :16] = target[:, :16]
        out = grade(pred, candidates, rows)
        draws = np.random.default_rng(853003).integers(32, size=(4096, 2, 32))
        halves = (draws < 16).mean(axis=-1)
        paired = np.quantile(1 - halves.prod(1), (0.025, 0.975))
        best = np.quantile(1 - halves.max(1), (0.025, 0.975))
        for metric in range(2):
            np.testing.assert_allclose(out["pathInterval"][0, metric, 0], paired)
            np.testing.assert_allclose(out["interval"][2, 1, metric, 1], best)

    def test_different_thresholds_and_positive_lower_bound(self):
        pred, candidates, rows, target = _example()
        # Fail a quarter of orders in one language/destination combination.
        # Both rates differ by 6.25 points across the complete panel.
        subset = rows[:, 0, 0].ravel()
        pred[0, 0, :, 0][:, subset, :8] = (target[subset, :8] + 1) % 8
        # One missing family clears the marked threshold but can be drawn zero times.
        pred[0, 1, :, 0] = (target + 1) % 8
        family = rows[0].ravel()
        pred[1, 1, :, 0][:, family] = (target[family] + 1) % 8
        out = grade(pred, candidates, rows)
        np.testing.assert_array_equal(out["pathPassed"][0, :, 0], [False, True])
        self.assertEqual(out["pathDelta"][1, 0, 1], 1 / 32)
        self.assertEqual(out["pathInterval"][1, 0, 1, 0], 0)
        np.testing.assert_array_equal(out["improved"], [False, True])
        np.testing.assert_array_equal(out["additional"], [False, False])

    def test_invalid_layout_or_prior_shuffle(self):
        pred, candidates, rows, _ = _example()
        with self.assertRaises(ValueError):
            grade(pred[:2], candidates, rows)
        with self.assertRaises(ValueError):
            grade(pred, candidates[:, [0, 0]], rows)
        with self.assertRaises(ValueError):
            grade(pred, candidates, rows % 255)
        with self.assertRaises(AssertionError):
            _rows(np.random.default_rng(851803).permutation(256), np.arange(256))


if __name__ == "__main__":
    unittest.main()
