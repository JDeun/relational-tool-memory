"""Synthetic release tests for history reliability and paired world comparisons."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaypriority_score as score

eq = np.testing.assert_array_equal


def fixture():
    source = np.zeros((3, 256, 64), dtype=np.int64)
    prob = np.full((3, 256, 5, 64), 0.25)
    prob[:, :, [0, 2, 3, 4], 0] = 0.75
    progress = np.full((4, 3, 256, 64), 0.5)
    progress[1, :, :, :3] += 2e-12
    progress[2, :, :, :5] += 5e-13
    progress[3] = prob[:, :, 1]
    counter = prob[:, :, 1].copy()
    counter[0, 0, :4] = 1
    counter[1, :, 0] = 0.5 + 1e-12
    counter[2, :, 0] = 0.5 + 2e-12
    return {"prob": prob, "progress": progress, "counter": counter}, source


class PriorityScoreTest(unittest.TestCase):
    def test_report_exact_hit_boundary_ties_and_counterfactual(self):
        lock, source = fixture()
        seeds = np.arange(256)
        rows = {8998: {"seeds": seeds}, 9000: lock}
        with (
            patch.object(score.data, "read", side_effect=rows.__getitem__),
            patch.object(score.data, "PINS", {8998: "data", 9000: "decisions"}),
            patch.object(score.data, "labels", return_value=source) as labels,
        ):
            meta, out = score.report()
        labels.assert_called_once_with(seeds)
        self.assertEqual(meta["run"], 9001)
        self.assertEqual(meta["sources"], ["data", "decisions"])
        self.assertEqual(meta["seed"], 899807)
        self.assertEqual(len(out), 9)
        eq(out["meanHits"], [[63, 64, 63, 63, 63]] * 3)
        eq(out["delta"], [[1, 0, 1, 1, 1]] * 3)
        eq(out["ci"], np.repeat(out["delta"][..., None], 2, axis=2))
        eq(out["progressHits"], [[64] * 3, [61] * 3, [64] * 3, [64] * 3])
        eq(out["changed"], [4, 0, 256])
        for k in ("strong", "passed", "harm"):
            eq(out[k], [k != "harm"] * 3)
            self.assertEqual(out[k].dtype, np.bool_)

    def test_both_controls_and_strict_brier_for_each_analytic_method(self):
        for comparator in (3, 4):
            lock, source = fixture()
            p = lock["prob"]
            # Offset a 0.5 increase in squared loss with eight decreases of 1/16.
            p[0, :, comparator, 1:9] = 0
            p[1, 0, comparator, 0] = 0.25
            p[2, :, 0, 1:] = 0
            out = score.summarize(lock, source)
            eq(out["passed"], [True, True, True])
            eq(out["strong"], [False, False, True])
            eq(out["harm"], [False, False, True])
            self.assertEqual(out["brier"][0, comparator], out["brier"][0, 1])
            self.assertLess(out["delta"][1, comparator], 1)

    def test_unstable_gain_and_one_weak_baseline_fail(self):
        lock, source = fixture()
        p = lock["prob"]
        p[0, :, 0] = 0.25
        p[0, :8, 0] = 0.75
        p[0, 8:12, 1] = 0.75
        p[1, 0, 2, 0] = 0.25
        out = score.summarize(lock, source)
        self.assertEqual(out["delta"][0, 0], 1)
        self.assertLessEqual(out["ci"][0, 0, 0], 0)
        eq(out["passed"], [False, False, True])
        eq(out["strong"], out["passed"])

    def test_independent_resampling_and_brier(self):
        rng = np.random.default_rng(607)
        lock, source = fixture()
        source[:] = rng.integers(2, size=source.shape)
        for values in lock.values():
            values[:] = rng.random(values.shape)
        out = score.summarize(lock, source)
        draws = np.random.default_rng(899807).integers(256, size=(4096, 256))
        for regime in range(3):
            y = source[regime]
            p = lock["prob"][regime]
            scores = ((p > 0.5 + 1e-12) == y[:, None]).sum(-1)
            for method in range(5):
                net = scores[:, 1] - scores[:, method]
                bounds = np.percentile(net[draws].mean(-1), [2.5, 97.5])
                eq(out["ci"][regime, method], bounds)
                residual = np.where(y, 1 - p[:, method], p[:, method])
                self.assertAlmostEqual(
                    out["brier"][regime, method], np.mean(residual**2)
                )

    def test_incomplete_or_invalid_direction_panel(self):
        for key in ("prob", "progress", "counter"):
            lock, source = fixture()
            for value in (np.nan, -0.01, 1.01):
                lock[key].flat[0] = value
                with self.assertRaises(ValueError):
                    score.summarize(lock, source)
            with self.assertRaises(ValueError):
                score.summarize(lock | {key: lock[key][:-1]}, source)
        lock, source = fixture()
        source[0, 0, 0] = 2
        with self.assertRaises(ValueError):
            score.summarize(lock, source)
