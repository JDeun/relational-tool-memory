"""Synthetic checks of the cohort comparisons, calibration and progress."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaycohort_score as score

eq = np.testing.assert_array_equal


def fixture():
    rng = np.random.default_rng(30)
    obs = {"seeds": np.arange(128), "changed": rng.integers(2, size=(128, 64))}
    truth = {"source": rng.integers(2, size=(3, 128, 64))}
    prob = rng.random((3, 128, 6, 64), dtype=np.float32)
    progress = rng.random((3, 128, 4, 64), dtype=np.float32)
    progress[:, :, 0] = 0.5
    progress[:, :, 3] = prob[:, :, 0]
    return (
        obs,
        {"pred": (prob > 0.5).astype(int), "prob": prob, "progress": progress},
        truth,
    )


class TestCohortScore(unittest.TestCase):
    def test_report_shapes_progress_ties_and_float64_brier(self):
        obs, lock, truth = fixture()
        with (
            patch.object(score.data, "PINS", {8964: "data", 8970: "lock"}),
            patch.object(score.old, "read", side_effect={8964: obs}.__getitem__),
            patch.object(score.data, "read", side_effect={8970: lock}.__getitem__),
            patch.object(score.old, "labels", return_value=truth) as labels,
        ):
            meta, result = score.report()
        labels.assert_called_once_with(obs["seeds"])
        self.assertEqual(meta["run"], 8971)
        self.assertEqual(meta["sources"], ["data", "lock"])
        self.assertEqual(meta["seed"], 896806)
        self.assertEqual(len(result), 10)
        for key in ("hits", "changedHits", "brier"):
            self.assertEqual(result[key].shape, (3, 128, 6))
        for key in ("meanHits", "meanBrier", "delta"):
            self.assertEqual(result[key].shape, (3, 6))
        for key in ("poolPass", "analyticPass"):
            self.assertEqual(result[key].shape, (3,))
            self.assertEqual(result[key].dtype, np.bool_)
        self.assertEqual(result["ci"].shape, (3, 6, 2))
        self.assertEqual(result["meanProgress"].shape, (3, 4))
        self.assertEqual(result["brier"].dtype, np.float64)
        source = truth["source"]
        for arm in range(6):
            right = lock["pred"][:, :, arm] == source
            eq(result["hits"][:, :, arm], right.sum(2))
            eq(result["changedHits"][:, :, arm], (right * obs["changed"]).sum(2))
            p = lock["prob"][:, :, arm].astype(np.float64)
            brier = np.where(source, (1 - p) ** 2, p**2).mean(2)
            eq(result["brier"][:, :, arm], brier)
            np.testing.assert_allclose(
                result["meanBrier"][:, arm], brier.mean(1), atol=1e-14, rtol=0
            )
            eq(result["meanHits"][:, arm], right.sum(2).mean(1))
        for step in range(4):
            correct = (lock["progress"][:, :, step] > 0.5) == source
            eq(result["meanProgress"][:, step], correct.sum((1, 2)) / 128)

    def test_paired_bootstrap_recounts_explicit_world_draws(self):
        result = score.summarize(*fixture())
        draws = np.random.default_rng(896806).integers(128, size=(4096, 128))
        for regime, method in np.ndindex(3, 6):
            hits = result["hits"][regime]
            net = hits[:, 0] - hits[:, method]
            self.assertEqual(result["delta"][regime, method], net.mean())
            means = net[draws].mean(1)
            eq(result["ci"][regime, method], np.percentile(means, [2.5, 97.5]))

    def test_exact_half_hit_weak_interval_and_calibration_requirements(self):
        obs, lock, truth = fixture()
        truth["source"].fill(0)
        prob = lock["prob"]
        prob.fill(0.25)
        # The full method gains exactly half a hit per world against each control.
        prob[:, :64, 1:5, 0] = 0.75
        # Same mean improvement, but all losses occur in one world.
        prob[1, :, 2] = 0.25
        prob[1, 0, 2] = 0.75
        # A mixed analytic method losing half a hit with a lower Brier score.
        prob[1, :, 4] = 0.0
        prob[1, :64, 4, 0] = 0.75
        # One fewer win puts the mean below the threshold.
        prob[2, 0, 3:5, 0] = 0.25
        lock["pred"] = (prob > 0.5).astype(int)
        result = score.summarize(obs, lock, truth)
        eq(result["delta"][0, 1:5], 0.5)
        self.assertEqual(result["ci"][1, 2, 0], 0)
        self.assertGreater(result["ci"][1, 4, 0], 0)
        self.assertLess(result["meanBrier"][1, 4], result["meanBrier"][1, 0])
        eq(result["poolPass"], [True, False, False])
        eq(result["analyticPass"], [True, False, False])

        # Eight exact predictions offset one squared-error increase of 0.5.
        prob[0, :64, 4, 1:9] = 0
        tied = score.summarize(obs, lock, truth)
        self.assertEqual(tied["meanBrier"][0, 4], tied["meanBrier"][0, 0])
        self.assertFalse(tied["analyticPass"][0])

    def test_reject_nonfinite_and_malformed_fields(self):
        for key in ("progress", "prob", "pred"):
            obs, lock, truth = fixture()
            lock[key].flat[0] = 2 if key == "pred" else np.nan
            with self.assertRaises(ValueError):
                score.summarize(obs, lock, truth)
        obs, lock, truth = fixture()
        lock["progress"] = lock["progress"][:, :, 1:]
        with self.assertRaises(ValueError):
            score.summarize(obs, lock, truth)
