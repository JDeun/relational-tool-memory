"""Synthetic tests for paired address clusters and one-time preparation costs."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayaxis_score as score

eq = np.testing.assert_array_equal


def fixture():
    target = np.arange(512).reshape(2, 64, 4) % 2
    pred = np.tile(target, (2, 7, 1, 1, 1))
    pred[:, :, 0, :32:8, 0] ^= 1
    pred[:, 1] = target
    rows = []
    for _ in range(2):
        shape = (7, 2, 64, 4)
        wall = np.ones(shape)
        wall[1] = 0.5
        peak = np.full(shape, 60)
        peak[[0, 6]] = 96
        peak[2, 1, 63, 3] = 150
        energy = np.full((7, 16, 2), 2**54, dtype=np.int64)
        energy[..., 1] += 32
        energy[1, :, 1] -= 1
        general = np.zeros((24, 4))
        general[0, 1] = 0.48
        general[2, 3] = 1
        rows.append(
            {
                "wallMs": wall,
                "peakExtra": peak,
                "tokens": np.ones(shape, dtype=np.int64),
                "early": np.zeros(shape, dtype=np.int64),
                "mJ": energy,
                "setupMs": np.full(64, 2.0),
                "setupMJ": np.array([30, 46]),
                "setupPeak": np.array(80),
                "general": general,
                "diagnostic": np.zeros((3, 64)),
            }
        )
    return rows, {"pred": pred, "ownChanges": np.array([1, 2])}, target


class AxisScoreTest(unittest.TestCase):
    def test_report_setup_costs_and_exact_boundaries(self):
        raw, lock, target = fixture()
        seeds = np.array([42, 43])
        rows = {8991: {"seeds": seeds}, 8993: raw[0], 8994: raw[1], 8995: lock}
        pins = {n: str(n) for n in rows}
        with (
            patch.object(score.data, "PINS", pins),
            patch.object(score.data, "read", side_effect=rows.__getitem__),
            patch.object(score.data, "labels", return_value=target) as labels,
        ):
            meta, out = score.report()
        labels.assert_called_once_with(seeds)
        self.assertEqual(meta["run"], 8996)
        self.assertEqual(meta["sources"], list(pins.values()))
        self.assertEqual(meta["seed"], 899105)
        self.assertEqual(len(out), 14)
        eq(out["hits"], [[508, 512, 508, 508, 508, 508, 508]] * 2)
        eq(out["delta"], 512 - out["hits"])
        eq(out["ci"], np.repeat(out["delta"][..., None], 2, axis=2))
        eq(out["wallMs"], [[512, 384, 640, 640, 640, 640, 512]] * 2)
        eq(out["p95"], [[1, 0.5, 1, 1, 1, 1, 1]] * 2)
        eq(out["peak"], [[96, 80, 150, 80, 80, 80, 96]] * 2)
        eq(out["goodput"], 1000 * out["hits"] / out["wallMs"])
        energy = np.array([[512, 512, 528, 528, 528, 528, 512]] * 2)
        eq(out["joulesPerCorrect"], energy / (1000 * out["hits"]))
        eq(out["meanKL"], [0.02, 0.02])
        eq(out["maxKL"], [0.48, 0.48])
        eq(out["topChanges"], [1, 1])
        for key in ("preserved", "better", "efficient"):
            eq(out[key], [True, True])

    def test_cluster_interval_includes_two_worlds_and_swapped_addresses(self):
        raw, lock, target = fixture()
        rng = np.random.default_rng(72)
        lock["pred"][:] = rng.integers(2, size=lock["pred"].shape)
        result = score.summarize(raw, lock, target)
        draws = np.random.default_rng(899105).integers(4, size=(4096, 4))
        for model in range(2):
            counts = np.zeros((7, 4), dtype=int)
            for i in range(64):
                correct = lock["pred"][model, :, :, i] == target[:, i]
                counts[:, (i // 8) % 4] += correct.sum((1, 2))
            eq(result["hits"][model], counts.sum(1))
            boot = counts[:, draws].sum(2)
            bounds = np.percentile(boot[1] - boot, [2.5, 97.5], axis=1)
            eq(result["ci"][model], bounds.T)

    def test_accuracy_preservation_and_own_edit_required(self):
        for col, value in ((0, 1e-15), (1, 0.01), (3, 2)):
            raw, lock, target = fixture()
            raw[0]["general"][1, col] = value
            lock["ownChanges"][1] = 0
            out = score.summarize(raw, lock, target)
            eq(out["preserved"], [False, True])
            eq(out["better"], False)
            eq(out["efficient"], False)
        raw, lock, target = fixture()
        # Four net gains concentrated entirely in one cluster have zero lower bound.
        lock["pred"][0, 3] = target
        lock["pred"][0, 3, 1, 32] ^= 1
        lock["pred"][1, 4, 0, 0, 0] ^= 1
        out = score.summarize(raw, lock, target)
        self.assertEqual(out["ci"][0, 3, 0], 0)
        self.assertEqual(out["delta"][1, 4], 3)
        eq(out["better"], False)

    def test_each_measured_limit_and_invalid_counter(self):
        for key in ("wallMs", "p95", "peakExtra", "setupMJ"):
            raw, lock, target = fixture()
            if key == "wallMs":
                raw[0][key][1] = 0.9
            elif key == "p95":
                raw[0]["wallMs"][1, 0, :8] = 1.1
            elif key == "peakExtra":
                raw[0][key][1, 0, 0, 0] = 81
            else:
                raw[0][key][1] += 10
            out = score.summarize(raw, lock, target)
            eq(out["better"], True)
            eq(out["efficient"], [False, True])
        for key in ("setupMJ", "mJ"):
            raw, lock, target = fixture()
            raw[1][key].flat[1] = raw[1][key].flat[0]
            with self.assertRaises(ValueError):
                score.summarize(raw, lock, target)
