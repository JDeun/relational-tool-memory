"""Synthetic comparisons against independent paired draws and timed budgets."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayalignment_score as score

eq = np.testing.assert_array_equal


def fixture():
    rng = np.random.default_rng(153)
    source = rng.integers(2, size=(3, 128, 64), dtype=np.int8)
    target = rng.integers(2, size=(3, 128, 64, 4), dtype=np.int8)
    choice = np.repeat(source[None, :, :, None], 2, axis=0).repeat(6, axis=3)
    pred = np.repeat(target[None, :, :, None], 2, axis=0).repeat(6, axis=3)
    for method in (0, 1, 3, 4):
        choice[:, :, :64, method, 0] ^= 1
        pred[:, :, :, method, 0, 0] ^= 1
    raw = []
    for _ in range(2):
        energy = np.full((6, 8, 2), 2**54, dtype=np.int64)
        energy[..., 1] += 255
        energy[2, :, 1] += 1
        raw.append(
            {
                "wallMs": np.ones((6, 64, 4)),
                "peakExtra": np.full((6, 64, 4), 64),
                "mJ": energy,
            }
        )
    return raw, {"choice": choice, "pred": pred}, {"source": source, "target": target}


class AlignmentScoreTest(unittest.TestCase):
    def test_report_and_thresholds_at_equality(self):
        raw, lock, truth = fixture()
        seeds = np.arange(128)
        records = {8973: {"seeds": seeds}, 8975: raw[0], 8976: raw[1], 8977: lock}
        pins = {n: str(n) for n in (8948, *records)}
        with (
            patch.object(score.data, "PINS", pins),
            patch.object(score.data, "read", side_effect=records.__getitem__),
            patch.object(score.data, "labels", return_value=truth) as labels,
        ):
            meta, out = score.report()
        labels.assert_called_once_with(seeds)
        self.assertEqual(meta["run"], 8978)
        self.assertEqual(meta["sources"], list(pins.values()))
        self.assertEqual(meta["seed"], 897305)
        self.assertEqual(len(out), 17)
        for key in ("sourceHits", "hits"):
            self.assertEqual(out[key].shape, (2, 3, 128, 6))
        for key in ("meanSource", "meanHits", "deltaSource", "delta"):
            self.assertEqual(out[key].shape, (2, 3, 6))
        for key in ("ciSource", "ci"):
            self.assertEqual(out[key].shape, (2, 3, 6, 2))
        for key in ("passed", "strong", "efficient"):
            self.assertEqual(out[key].shape, (2,) if key == "efficient" else (2, 3))
            self.assertEqual(out[key].dtype, np.bool_)
            eq(out[key], True)
        eq(out["deltaSource"][..., [0, 1, 3, 4]], 0.5)
        eq(out["delta"][..., [0, 1, 3, 4]], 1)
        eq(out["delta"][..., [2, 5]], 0)
        eq(out["joulesPerCorrect"][..., :5], 0.008)
        eq(out["peak"], 64)
        eq(out["wallMs"], 256)
        eq(out["p95"], 1)
        eq(out["goodput"], 1000 * out["timedHits"] / 256)

    def test_exact_model_regime_alignment_and_paired_bootstrap(self):
        raw, lock, truth = fixture()
        rng = np.random.default_rng(44)
        for values in lock.values():
            values[:] = rng.integers(2, size=values.shape)
        out = score.summarize(raw, lock, truth)
        draws = np.random.default_rng(897305).integers(128, size=(4096, 128))
        for model, regime in np.ndindex(2, 3):
            for x, y, key, mean, delta, ci in (
                (
                    "choice",
                    "source",
                    "sourceHits",
                    "meanSource",
                    "deltaSource",
                    "ciSource",
                ),
                ("pred", "target", "hits", "meanHits", "delta", "ci"),
            ):
                correct = lock[x][model, regime] == truth[y][regime, :, None]
                hits = correct.reshape(128, 6, -1).sum(-1)
                eq(out[key][model, regime], hits)
                eq(out[mean][model, regime], hits.mean(0))
                net = hits[:, 2, None] - hits
                eq(out[delta][model, regime], net.mean(0))
                sampled = net[draws].mean(1)
                eq(
                    out[ci][model, regime],
                    np.percentile(sampled, [2.5, 97.5], axis=0).T,
                )
        eq(out["timedHits"], out["hits"][:, 1, 0])

    def test_both_effects_and_both_types_of_comparator_required(self):
        raw, lock, truth = fixture()
        # Gain concentrated in just one world. The source interval reaches zero.
        lock["choice"][0, 0, :, 0] = truth["source"][0]
        lock["choice"][0, 0, 0, 0] ^= 1
        # One fewer answer and one fewer source than the minimum.
        lock["pred"][1, 1, 2, 4, 0, 0] ^= 1
        lock["choice"][0, 2, 2, 1, 0] ^= 1
        out = score.summarize(raw, lock, truth)
        self.assertEqual(out["deltaSource"][0, 0, 0], 0.5)
        self.assertEqual(out["ciSource"][0, 0, 0, 0], 0)
        eq(out["passed"], [[False, True, False], [True, True, True]])
        eq(out["strong"], [[False, True, False], [True, False, True]])
        eq(out["efficient"], [True, False])

    def test_each_resource_condition_on_either_control(self):
        for control in (3, 4):
            for field in ("throughput", "p95", "peak", "energy"):
                raw, lock, truth = fixture()
                if field == "throughput":
                    raw[0]["wallMs"][control, 0, :2] = 0.5
                elif field == "p95":
                    raw[0]["wallMs"][control] = 0.5
                    raw[0]["wallMs"][control, 0, 0] = 512
                elif field == "peak":
                    raw[0]["peakExtra"][control] = 63
                else:
                    raw[0]["mJ"][control, 0, 1] -= 1
                with self.subTest(control=control, field=field):
                    eq(score.summarize(raw, lock, truth)["efficient"], [False, True])

    def test_invalid_measurements_and_empty_timed_denominator(self):
        for field, value in (
            ("wallMs", np.inf),
            ("peakExtra", -1),
            ("mJ", -1),
            ("mJ", 2**54 + 255),
        ):
            raw, lock, truth = fixture()
            raw[0][field].flat[0] = value
            with self.assertRaises(ValueError):
                score.summarize(raw, lock, truth)
        raw, lock, truth = fixture()
        lock["pred"][1, 1, 0, 5] = 1 - truth["target"][1, 0]
        with self.assertRaises(ValueError):
            score.summarize(raw, lock, truth)
