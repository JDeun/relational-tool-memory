"""Synthetic checks of batched setup, cumulative prefixes and paired effects."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaypacked_score as score

eq = np.testing.assert_array_equal


def fixture():
    target = np.arange(1024).reshape(4, 64, 4) % 2
    pred = np.tile(target, (2, 6, 1, 1, 1))
    pred[:, :, 0, ::8, 0] ^= 1
    pred[:, 0, 3, ::8, 1] ^= 1
    pred[:, 1] = target
    rows = []
    for _ in range(2):
        shape = (6, 4, 64, 4)
        gate = np.zeros((2, 5, 64), dtype=bool)
        gate[0, 0, 1] = gate[1, 0, 3] = True
        gate[1, 1:] = True
        setup_mj = np.tile([1000, 1500], (2, 5, 1))
        setup_mj[1, 0, 1] = 1224
        setup_peak = np.full((2, 5), 1000)
        setup_peak[1, 0] = 100
        wall = np.ones(shape)
        wall[1] = 0.5
        wall[2] = 0.75
        peak = np.full(shape, 80)
        peak[[0, 4]] = 120
        peak[5, 3, 63, 3] = 150
        energy = np.full((6, 32, 2), 2**54, dtype=np.int64)
        energy[..., 1] += 32
        energy[1, :, 1] -= 12
        general = np.zeros((24, 4))
        general[0, 1] = 0.48
        general[2, 3] = 1
        rows.append(
            {
                "setupMs": np.array(
                    [[100, 99, 101, 102, 98], [64, 48, 49, 50, 52]], dtype=float
                ),
                "setupPeak": setup_peak,
                "setupTokens": np.full((2, 5), 2048),
                "setupMJ": setup_mj,
                "gate": gate,
                "wallMs": wall,
                "peakExtra": peak,
                "tokens": np.ones(shape, dtype=np.int64),
                "early": np.zeros(shape, dtype=np.int64),
                "mJ": energy,
                "general": general,
            }
        )
    return rows, {"pred": pred, "ownChanges": np.array([1, 2])}, target


class PackedScoreTest(unittest.TestCase):
    def test_report_observed_prefixes_and_once_per_path_charges(self):
        raw, lock, target = fixture()
        seeds = np.arange(4)
        rows = {9007: {"seeds": seeds}, 9009: raw[0], 9010: raw[1], 9011: lock}
        pins = {n: str(n) for n in rows}
        with (
            patch.object(score.data, "PINS", pins),
            patch.object(score.data, "read", side_effect=rows.__getitem__),
            patch.object(score.data, "labels", return_value=target) as labels,
        ):
            meta, out = score.report()
        labels.assert_called_once_with(seeds)
        self.assertEqual(meta["run"], 9012)
        self.assertEqual(meta["sources"], list(pins.values()))
        self.assertEqual(meta["seed"], 900707)
        self.assertEqual(len(out), 20)
        eq(out["setupMedian"], [[100, 50]] * 2)
        eq(out["gateDiff"], [2, 2])
        eq(out["packed"], True)
        eq(out["hits"][:, 0], [[248, 504, 760, 1008]] * 2)
        eq(out["peak"], [[120, 100, 100, 100, 120, 150]] * 2)
        eq(out["p95"], [[1, 0.5, 0.75, 1, 1, 1]] * 2)
        for k in range(6):
            requests = np.arange(256, 1025, 256)
            setup = k not in (0, 4)
            elapsed = requests * [1, 0.5, 0.75, 1, 1, 1][k] + 64 * setup
            mj = requests * (20 if k == 1 else 32) / 32 + 224 * setup
            eq(out["wallMs"][:, k], [elapsed, elapsed])
            eq(out["joulesPerCorrect"][:, k], mj / (1000 * out["hits"][:, k]))
        eq(out["goodput"], 1000 * out["hits"] / out["wallMs"])
        eq(out["delta"], [[16, 0, 8, 8, 8, 8]] * 2)
        eq(out["lateDelta"], [8, 8])
        eq(out["meanKL"], [0.02, 0.02])
        eq(out["maxKL"], [0.48, 0.48])
        eq(out["topChanges"], [1, 1])
        for key in ("preserved", "latePass", "better", "efficient"):
            eq(out[key], [True, True])

    def test_paired_eight_policy_groups_keep_every_world(self):
        raw, lock, target = fixture()
        rng = np.random.default_rng(310)
        lock["pred"][:] = rng.integers(2, size=lock["pred"].shape)
        out = score.summarize(raw, lock, target)
        draws = np.random.default_rng(900707).integers(8, size=(4096, 8))
        weights = np.stack([np.bincount(x, minlength=8) for x in draws])
        for model in range(2):
            correct = lock["pred"][model] == target
            groups = np.stack(
                [block.sum((1, 2, 3)) for block in np.split(correct, 8, axis=2)]
            )
            sampled = weights @ groups
            interval = np.percentile(sampled[:, 1, None] - sampled, [2.5, 97.5], axis=0)
            eq(out["ci"][model], interval.T)
            eq(
                out["lateCI"][model],
                np.percentile(sampled[:, 2] - sampled[:, 0], [2.5, 97.5]),
            )
            eq(
                out["delta"][model],
                out["hits"][model, 1, -1] - out["hits"][model, :, -1],
            )

    def test_gate_identity_speed_and_preservation_are_separate(self):
        raw, lock, target = fixture()
        raw[0]["gate"][1, 0, 5] = True
        raw[1]["setupMs"][1] += 1
        raw[0]["general"][2, 0] = 1e-8
        lock["ownChanges"][1] = 0
        raw[1]["wallMs"][2] = 1
        out = score.summarize(raw, lock, target)
        eq(out["packed"], False)
        eq(out["latePass"], [True, False])
        eq(out["preserved"], [False, True])
        eq(out["better"], False)
        eq(out["efficient"], False)

    def test_all_comparators_and_full_resource_limits_matter(self):
        for key in ("peakExtra", "wallMs", "mJ"):
            raw, lock, target = fixture()
            if key == "wallMs":
                raw[0][key][1, 0, :16] = 1.25
            elif key == "peakExtra":
                raw[0][key][1, 3, 0, 0] = 101
            else:
                raw[0][key][1, -1, 1] += 400
            lock["pred"][1, 5, 0, 0, 0] ^= 1
            out = score.summarize(raw, lock, target)
            eq(out["better"], [True, False])
            eq(out["efficient"], False)
        raw, lock, target = fixture()
        raw[0]["wallMs"][1] = 1
        out = score.summarize(raw, lock, target)
        eq(out["better"], [False, True])

    def test_invalid_setup_or_counters(self):
        for key, value in (
            ("setupTokens", 0),
            ("wallMs", np.inf),
            ("setupMs", np.nan),
            ("setupPeak", -1),
            ("mJ", -1),
            ("setupMJ", 1500),
            ("early", 2),
        ):
            raw, lock, target = fixture()
            raw[1][key].flat[0] = value
            with self.subTest(field=key), self.assertRaises(ValueError):
                score.summarize(raw, lock, target)
        raw, lock, target = fixture()
        raw[0]["gate"] = raw[0]["gate"][:, :4]
        with self.assertRaises(ValueError):
            score.summarize(raw, lock, target)
