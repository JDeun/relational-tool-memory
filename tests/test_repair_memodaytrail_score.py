"""Synthetic changing streams for the R9022 confidence and accuracy metrics."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaytrail_score as score

eq = np.testing.assert_array_equal


def fixture():
    source = np.zeros((128, 36, 64), dtype=np.int64)
    asked = np.broadcast_to(np.arange(64) % 8 < 3, source.shape).copy()
    p = np.full((128, 36, 5, 64), 0.5)
    p[:96, :, 0] = np.repeat([0.125, 0.375, 0.25], 12)[:, None]
    # The stationary streams deliberately favor the controls.
    p[96:, :, 0] = 1
    p[96:, :, 1:] = 0
    return {"prob": p, "asked": asked}, source


class TrailScoreTest(unittest.TestCase):
    def test_report_stationary_exclusion_and_daily_hit_ties(self):
        lock, source = fixture()
        lock["prob"][96:, :, 2, 0] = 0.5 + 1e-12
        lock["prob"][96:, :, 3, 0] = 0.5 + 2e-12
        seeds = np.arange(128)
        rows = {9019: {"seeds": seeds}, 9021: lock}
        with (
            patch.object(score.data, "read", side_effect=rows.__getitem__),
            patch.object(score.data, "PINS", {9019: "streams", 9021: "policy"}),
            patch.object(score.data, "labels", return_value=source) as labels,
        ):
            meta, out = score.report()
        labels.assert_called_once_with(seeds)
        self.assertEqual(meta["run"], 9022)
        self.assertEqual(meta["sources"], ["streams", "policy"])
        self.assertEqual(meta["seed"], 901908)
        self.assertEqual(len(out), 11)
        eq(out["hits"], [[64] * 5] * 3 + [[0, 64, 64, 63, 64]])
        phase_loss = np.square([0.125, 0.375, 0.25])
        for name in ("phases", "first", "last"):
            self.assertEqual(out[name].shape, (4, 3, 5))
            eq(out[name][0, :, 0], phase_loss)
        np.testing.assert_allclose(out["brier"][:3, 0], phase_loss.mean())
        np.testing.assert_allclose(out["gain"], [0] + [0.25 - phase_loss.mean()] * 4)
        eq(out["ci"], np.repeat(out["gain"][:, None], 2, axis=1))
        for name in ("passed", "strong", "recovery"):
            self.assertIsInstance(out[name], np.bool_)
            self.assertTrue(out[name])

    def test_first_and_last_windows_and_unasked_only(self):
        lock, source = fixture()
        adaptive = lock["prob"][:32, :, 0]
        adaptive[:, 12:15] = 1
        adaptive[:, 21:24] = np.where(lock["asked"][:32, 21:24], 1.0, 0.25)
        out = score.summarize(lock, source)
        self.assertEqual(out["first"][0, 1, 0], 1)
        self.assertEqual(out["last"][0, 1, 0], (24 + 40 * 0.25**2) / 64)
        eq(out["confidence"][0, :, 0], [0.375, 0.25, 0.25])
        self.assertFalse(out["recovery"])
        adaptive[:, 9:12] = 0.5
        adaptive[:, 33:36] = 0
        self.assertFalse(score.summarize(lock, source)["recovery"])

    def test_required_controls_and_gain_cutoff(self):
        lock, source = fixture()
        p = lock["prob"]
        p[:96, :, 0] = 0
        for arm in (1, 2, 3, 4):
            p[:96, :, arm] = 0.02
            out = score.summarize(lock, source)
            self.assertGreater(out["ci"][arm, 0], 0)
            self.assertEqual(out["passed"], arm >= 3)
            self.assertFalse(out["strong"])
            p[:96, :, arm] = 0.5

    def test_bootstrap_keeps_streams_intact(self):
        lock, source = fixture()
        p = lock["prob"]
        p[:96, :, :2] = 0
        p[:4, :, 1] = 1
        p[4:7, :, 0] = 1
        out = score.summarize(lock, source)
        self.assertGreater(out["gain"][1], 0.0005)
        self.assertFalse(out["passed"])
        draws = np.random.default_rng(901908).integers(96, size=(4096, 96))
        gain = (draws < 4).sum(1) - ((draws >= 4) & (draws < 7)).sum(1)
        eq(out["ci"][1], np.percentile(gain / 96, [2.5, 97.5]))

    def test_reject_bad_inputs(self):
        lock, source = fixture()
        for key in lock:
            for invalid in (lock[key][:127], lock[key].astype(np.float32)):
                with self.assertRaises(ValueError):
                    score.summarize(lock | {key: invalid}, source)
        for value in (-0.01, 1.1, np.nan):
            lock["prob"].flat[0] = value
            with self.assertRaises(ValueError):
                score.summarize(lock, source)
        lock["prob"].flat[0] = 0
        with self.assertRaises(ValueError):
            score.summarize(lock, source + 2)
        lock["asked"][127, 35, 63] = True
        with self.assertRaises(ValueError):
            score.summarize(lock, source)
