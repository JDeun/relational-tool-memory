"""Synthetic order reversals, known neutral policies and paired Brier checks."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayorderless_score as score

eq = np.testing.assert_array_equal


def fixture():
    source = np.zeros((3, 256, 64), dtype=np.int64)
    mask = np.zeros_like(source, dtype=bool)
    # Exactly 90% fewer switches, then 80%, then a gain in one world alone.
    mask[0, :, :9] = True
    mask[1, :, :8] = True
    mask[2, 0, :10] = True
    p = np.full((3, 256, 5, 64), 0.5)
    p[:2, :, 0, :10] = 0.75
    p[:2, :, 1, :10] = 0.25
    p[2, 0, 0, :10] = 0.75
    p[2, 0, 1, :10] = 0.25
    # One probability moves without changing the selected source.
    p[:, :, 1, 10] = 0.125
    p[:, :, 2] = np.where(mask, 0.5, p[:, :, 0])
    p[:, :, 3] = np.where(mask, 0.5, p[:, :, 1])
    return {"prob": p, "mask": mask}, source


class OrderlessScoreTest(unittest.TestCase):
    def test_report_totals_reduction_boundary_and_uncertain_gain(self):
        lock, source = fixture()
        seeds = np.arange(256)
        records = {8987: {"seeds": seeds}, 8988: lock}
        with (
            patch.object(score.data, "PINS", {8987: "worlds", 8988: "locked"}),
            patch.object(score.data, "read", side_effect=records.__getitem__),
            patch.object(score.data, "labels", return_value=source) as labels,
        ):
            meta, out = score.report()
        labels.assert_called_once_with(seeds)
        self.assertEqual(meta["run"], 8989)
        self.assertEqual(meta["sources"], ["worlds", "locked"])
        self.assertEqual(meta["seed"], 898704)
        self.assertEqual(len(out), 8)
        eq(out["eligible"], [9 * 256, 8 * 256, 10])
        eq(out["swaps"], [[2560, 256], [2560, 512], [10, 0]])
        eq(out["moved"], out["swaps"] + 256)
        eq(out["meanHits"][0], [54, 64, 63, 64, 64])
        eq(out["brier"][:, 4], 0.25)
        eq(out["passed"], [True, False, False])
        self.assertGreater(out["gain"][2], 0.00005)
        self.assertEqual(out["ci"][2, 0], 0.0)
        self.assertEqual(out["gain"][0], 9 * (0.75**2 - 0.5**2) / 64)

    def test_paired_world_intervals_use_all_policies(self):
        rng = np.random.default_rng(602)
        lock, source = fixture()
        source[:] = rng.integers(2, size=source.shape)
        p = lock["prob"]
        p[:, :, :2] = rng.random(p[:, :, :2].shape)
        p[:, :, 2:4] = np.where(lock["mask"][:, :, None], 0.5, p[:, :, :2])
        out = score.summarize(lock, source)
        draws = np.random.default_rng(898704).integers(256, size=(4096, 256))
        weights = np.stack([np.bincount(draw, minlength=256) for draw in draws])
        for regime in range(3):
            y = source[regime, :, None, :]
            loss = np.where(y, (1 - p[regime]) ** 2, p[regime] ** 2)
            means = loss.mean((0, 2))
            np.testing.assert_allclose(out["brier"][regime], means)
            self.assertAlmostEqual(out["gain"][regime], means[0] - means[2])
            per_world = (loss[:, 0] - loss[:, 2]).mean(-1)
            interval = np.percentile(weights @ per_world / 256, [2.5, 97.5])
            np.testing.assert_allclose(out["ci"][regime], interval, atol=1e-14)

    def test_ties_small_gain_and_no_initial_swaps(self):
        lock, source = fixture()
        p = lock["prob"]
        p.fill(0.5)
        p[0, :, 0, 0] += 5e-13
        p[0, :, 0, 1] += 2e-12
        p[1, :, 0, 0] += 0.001
        p[2, 0, :2, :10] = 0.75
        out = score.summarize(lock, source)
        eq(out["meanHits"][0], [63, 64, 64, 64, 64])
        eq(out["swaps"], [[256, 0], [256, 0], [0, 0]])
        eq(out["moved"], out["swaps"])
        self.assertTrue(0 < out["gain"][1] < 0.00005)
        eq(out["passed"], False)

    def test_invalid_inputs_and_non_neutral_analytic_control(self):
        lock, source = fixture()
        for value in (np.nan, np.inf, -0.01, 1.01, 0.5 + 2e-12):
            lock["prob"][0, 0, 4, 0] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                score.summarize(lock, source)
        lock["prob"][0, 0, 4, 0] = 0.5 + 5e-13
        score.summarize(lock, source)
        for key in ("prob", "mask"):
            with self.assertRaises(ValueError):
                score.summarize(lock | {key: lock[key][:, :-1]}, source)
        source[0, 0, 0] = 2
        with self.assertRaises(ValueError):
            score.summarize(lock, source)
