"""Synthetic validation of severity limits and paired bilingual uncertainty."""

import unittest

import numpy as np
from rtm_repair_memotimemix_check import check

DEGREE = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(axis=1)


def reference(success, group):
    totals = np.array([128, 1024, 3584, 7168, 8960, 7168, 3584, 1024, 128])
    by_request = np.stack([success[DEGREE == k].sum(axis=0) for k in range(9)])
    counts = by_request.sum(axis=1)
    families = np.stack([by_request[:5, group % 8 == f].sum(axis=1) for f in range(8)])
    draws = np.random.default_rng(832904).integers(8, size=(4096, 8))
    sampled = families[draws].sum(axis=1)
    rates = np.concatenate([counts[None, :5], sampled]) / totals[None, :5, None]
    worst = np.minimum.reduce([rates[:, k] for k in range(5)])
    average = sum(rates[:, k] for k in range(5)) / 5
    scores = (worst, average, rates[:, 0])
    gaps = np.stack(
        [
            np.minimum.reduce([score[:, 0] - score[:, j] for j in range(1, 7)])
            for score in scores
        ]
    )
    ci = np.quantile(gaps[:, 1:], (0.025, 0.975), axis=1).T
    return {
        "counts": counts,
        "totals": totals,
        "performance": np.stack([s[0] for s in scores]),
        "delta": gaps[:, 0],
        "interval": ci,
        "passed": all(gaps[k, 0] >= 0.01 and ci[k, 0] > 0 for k in (0, 1))
        and gaps[2, 0] >= -0.02,
    }


class TestTimeMixCheck(unittest.TestCase):
    def test_resample_and_reselect_worst_severity_and_competitor(self):
        rng = np.random.default_rng(314)
        group = rng.permutation(128) // 8
        p = rng.uniform(0.1, 0.9, (9, 8, 7))
        success = (rng.random((256, 128, 7)) < p[DEGREE[:, None], group % 8]).astype(
            float
        )
        success[:, :, 0] = rng.random((256, 128))
        z = reference(success, group)
        out = check(success, group, z)
        self.assertEqual(set(out), set(z))
        self.assertEqual(out["counts"].dtype, np.float64)
        np.testing.assert_allclose(
            out["counts"].sum(axis=0), success.sum((0, 1)), atol=1e-9, rtol=0
        )
        self.assertEqual(out["totals"].sum(), 128 * 256)

    def test_clean_loss_is_bounded_only_by_point_estimate(self):
        group = np.repeat(np.arange(16), 8)
        success = np.zeros((256, 128, 7), float)
        success[DEGREE <= 4, :, 0] = True
        success[0, :, 6] = True
        success[DEGREE > 4, :, 2:6] = True
        for misses in (2, 3):
            success[0, :misses, 0] = False
            result = check(success, group, reference(success, group))
            self.assertLess(result["interval"][2, 0], -0.02)
            self.assertEqual(result["delta"][2], -misses / 128)
            self.assertEqual(result["passed"], misses == 2)
            self.assertAlmostEqual(result["performance"][1, 0], 1 - misses / 640)
            self.assertEqual(result["performance"][0, 2], 0)
            self.assertTrue((result["counts"][5:, 2:6] > 0).all())

    def test_positive_difference_is_insufficient_with_zero_lower_limit(self):
        group = np.tile(np.arange(16), 8)
        success = np.zeros((256, 128, 7), float)
        success[:, group % 8 == 2, 0] = True
        result = check(success, group, reference(success, group))
        np.testing.assert_array_equal(result["delta"], 0.125)
        np.testing.assert_array_equal(result["interval"][:, 0], 0)
        self.assertFalse(result["passed"])

    def test_fractional_expected_success_is_preserved(self):
        group = np.repeat(np.arange(16), 8)
        success = np.zeros((256, 128, 7), float)
        success[:, :, 0] = 0.5
        success[0, 0, 0] = 0.625
        success[:, :63, 6] = 1
        result = check(success, group, reference(success, group))
        self.assertEqual(result["counts"][0, 0], 64.125)
        self.assertEqual(result["delta"][0], 1 / 128)
        self.assertFalse(result["passed"])

    def test_bad_probabilities(self):
        group = np.repeat(np.arange(16), 8)
        success = np.ones((256, 128, 7), float)
        z = reference(success, group)
        for bad in (np.nan, np.inf, -0.01, 1.01):
            success[0, 0, 0] = bad
            with self.subTest(value=bad), self.assertRaises(ValueError):
                check(success, group, z)

    def test_reject_tampered_metrics_and_bad_panel(self):
        group = np.repeat(np.arange(16), 8)
        success = np.ones((256, 128, 7), float)
        z = reference(success, group)
        for key, value in z.items():
            bad = np.array(value)
            if key == "passed":
                bad = ~bad
            else:
                bad.flat[0] += 1
            with self.subTest(key=key), self.assertRaises(AssertionError):
                check(success, group, dict(z, **{key: bad}))
        for outcome, family in (
            (success[:255], group),
            (success.astype(int), group),
            (success.astype(np.float32), group),
            (success, group % 8),
            (success, group.astype(float)),
            (success, group + 1),
        ):
            with self.assertRaises(ValueError):
                check(outcome, family, z)
