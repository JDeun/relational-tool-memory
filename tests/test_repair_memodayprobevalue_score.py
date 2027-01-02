"""Synthetic checks for the allocation and source-selection comparisons."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayprobevalue_score as score

eq = np.testing.assert_array_equal


def fixture():
    source = np.zeros((3, 512, 64), dtype=np.int64)
    prob = np.full((3, 512, 7, 64), 0.25)
    prob[:, :256, [1, 2, 4, 5, 6], 0] = 0.75
    selected = np.zeros((3, 512, 7, 8), dtype=bool)
    for arm, start in enumerate((0, 1, 4, 0, 2, 3, 0)):
        selected[:, :, arm, start : start + 4] = True
    return {"prob": prob, "selected": selected}, source


class ProbeValueScoreTest(unittest.TestCase):
    def test_report_half_hit_boundary_and_intersection(self):
        lock, source = fixture()
        seeds = np.arange(512)
        rows = {9014: {"seeds": seeds}, 9016: lock}
        pins = {9014: "design", 9015: "training", 9016: "policy"}
        with (
            patch.object(score.data, "read", side_effect=rows.__getitem__),
            patch.object(score.data, "PINS", pins),
            patch.object(score.data, "labels", return_value=source) as labels,
        ):
            meta, out = score.report()
        labels.assert_called_once_with(seeds)
        self.assertEqual(meta["run"], 9017)
        self.assertEqual(meta["sources"], list(pins.values()))
        self.assertEqual(meta["seed"], 901405)
        self.assertEqual(len(out), 7)
        eq(out["agreement"], [[4, 3, 0, 4, 2, 1, 4]] * 3)
        eq(out["meanHits"], [[64, 63.5, 63.5, 64, 63.5, 63.5, 63.5]] * 3)
        eq(out["delta"], 64 - out["meanHits"])
        eq(out["passed"], [True] * 3)
        eq(out["strong"], [True] * 3)

    def test_all_three_direct_comparators_and_strict_tie(self):
        lock, source = fixture()
        for regime in range(3):
            lock["prob"][regime, 0, 4 + regime, 0] = 0.5 + 1e-12
            lock["prob"][regime, 0, 1, 0] = 0.5 + 2e-12
        out = score.summarize(lock, source)
        eq(out["passed"], [True] * 3)
        eq(out["strong"], [False] * 3)
        eq(out["delta"][:, 4:].diagonal(), [255 / 512] * 3)

    def test_uncertain_gain_or_lost_baseline_fails(self):
        lock, source = fixture()
        p = lock["prob"]
        p[0, :, 1] = 0.25
        p[0, :8, 1] = 0.75
        p[0, 8:12, 0] = 0.75
        p[1, 0, 2, 0] = 0.25
        out = score.summarize(lock, source)
        self.assertEqual(out["delta"][0, 1], 0.5)
        self.assertLessEqual(out["ci"][0, 1, 0], 0)
        eq(out["passed"], [False, False, True])
        eq(out["strong"], out["passed"])

    def test_world_bootstrap_and_brier(self):
        lock, source = fixture()
        rng = np.random.default_rng(672)
        source[:] = rng.integers(2, size=source.shape)
        p = lock["prob"]
        p[:] = rng.random(p.shape)
        out = score.summarize(lock, source)
        draws = np.random.default_rng(901405).integers(512, size=(4096, 512))
        for regime, arm in ((0, 1), (1, 6), (2, 3)):
            choices = p[regime] > 0.5 + 1e-12
            errors = (choices != source[regime, :, None]).sum(-1)
            gain = errors[:, arm] - errors[:, 0]
            bounds = np.percentile(gain[draws].mean(-1), [2.5, 97.5])
            eq(out["ci"][regime, arm], bounds)
            prob = p[regime, :, arm]
            loss = np.where(source[regime], 1 - prob, prob) ** 2
            self.assertAlmostEqual(out["brier"][regime, arm], loss.mean())

    def test_invalid_budget_controls_or_values(self):
        lock, source = fixture()
        for arm in (3, 6):
            selected = lock["selected"].copy()
            selected[1, 4, arm] = ~selected[1, 4, arm]
            with self.assertRaises(ValueError):
                score.summarize(lock | {"selected": selected}, source)
        for key in ("prob", "selected"):
            for invalid in (lock[key][:-1], lock[key].astype(np.float32)):
                with self.assertRaises(ValueError):
                    score.summarize(lock | {key: invalid}, source)
        for value in (np.nan, -0.1, 1.1):
            lock["prob"].flat[0] = value
            with self.assertRaises(ValueError):
                score.summarize(lock, source)
        lock["prob"].flat[0] = 0
        lock["selected"][2, 511, 5, 0] = True
        with self.assertRaises(ValueError):
            score.summarize(lock, source)
        with self.assertRaises(ValueError):
            score.summarize(fixture()[0], source + 2)
