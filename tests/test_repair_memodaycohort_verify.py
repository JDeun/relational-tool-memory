"""Synthetic checks for the R8972 learned relation audit."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaycohort_verify as audit

eq = np.testing.assert_array_equal


def fixture():
    changed = np.tile(np.arange(64) % 2, (128, 1))
    source = np.tile((np.arange(64) % 4 == 0).astype(np.int64), (3, 128, 1))
    pred = np.repeat(source[:, :, None], 6, axis=2)
    # One more correct prediction in half the worlds. Arm 3 misses by one
    # in the mixed regime. Independent gains all come from one world.
    for arm in (1, 2, 3, 4):
        pred[:2, :64, arm, arm] ^= 1
        pred[2, 0, arm] ^= 1
    pred[1, 63, 3, 3] ^= 1
    prob = pred.astype(float)
    # Equal Brier scores despite half a hit of advantage in the mixed regime.
    prob[1, :, 0, 1::2] = 0.125
    progress = np.empty((3, 128, 4, 64))
    progress[:, :, 0] = 0.5
    progress[:, :, 1] = 1 - source
    progress[:, :, 2] = source
    progress[:, :64, 2, 0] = 0.5
    progress[:, :, 3] = prob[:, :, 0]
    return (
        {"seeds": np.arange(128), "changed": changed},
        {"pred": pred, "prob": prob, "progress": progress},
        {"source": source},
    )


def expected(obs, lock, truth):
    source = truth["source"][:, :, None]
    correct = lock["pred"] == source
    hits = correct.sum(axis=-1)
    brier = ((lock["prob"] - source) ** 2).mean(axis=-1)
    draws = np.random.default_rng(896806).integers(128, size=(4096, 128))
    ci = np.zeros((3, 6, 2))
    for r in range(3):
        for k in range(1, 5):
            diff = hits[r, :, 0] - hits[r, :, k]
            ci[r, k] = np.percentile(diff[draws].mean(axis=1), [2.5, 97.5])
    return {
        "hits": hits,
        "changedHits": (correct * obs["changed"][None, :, None]).sum(-1),
        "brier": brier,
        "meanHits": hits.mean(1),
        "meanBrier": brier.mean(1),
        "delta": hits.mean(1)[:, :1] - hits.mean(1),
        "ci": ci,
        "meanProgress": np.tile([48, 0, 63.5, 64], (3, 1)),
        "poolPass": np.array([True, False, False]),
        "analyticPass": np.array([True, False, False]),
    }


class CohortVerifyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.score = expected(*fixture())

    def setUp(self):
        self.obs, self.lock, self.truth = fixture()

    def check(self):
        return audit.verify(self.obs, self.lock, self.truth, self.score)

    def test_three_controls_and_paired_intervals(self):
        result = self.check()
        eq(result["delta"][0], [0, 0.5, 0.5, 0.5, 0.5, 0])
        eq(result["delta"][1, 3], 63 / 128)
        eq(result["delta"][2, 1:5], 0.5)
        eq(result["ci"][2, 1:5, 0], 0)
        eq(result["poolPass"], [True, False, False])

    def test_analytic_advantage_requires_strict_brier_gain(self):
        result = self.check()
        eq(result["meanBrier"][1, [0, 4]], [1 / 128, 1 / 128])
        self.assertGreater(result["ci"][1, 4, 0], 0)
        eq(result["analyticPass"], [True, False, False])

    def test_progress_ties_choose_zero_and_changed_hits_use_changed_only(self):
        result = self.check()
        eq(result["meanProgress"][0], [48, 0, 63.5, 64])
        eq(result["changedHits"][0, 0], [32, 31, 32, 31, 32, 32])

    def test_bad_probabilities_or_predictions(self):
        for key, invalid in (
            ("pred", 2),
            ("progress", np.nan),
            ("prob", 1.1),
            ("changed", -1),
            ("source", 2),
        ):
            with self.subTest(key=key):
                obs, lock, truth = fixture()
                (obs | lock | truth)[key].flat[0] = invalid
                with self.assertRaisesRegex(ValueError, key):
                    audit.verify(obs, lock, truth, self.score)

    def test_tampered_metrics_rejected(self):
        for key, value in self.score.items():
            with self.subTest(key=key):
                invalid = ~value if value.dtype.kind == "b" else value + 1
                with self.assertRaisesRegex(AssertionError, key):
                    audit.verify(
                        self.obs, self.lock, self.truth, self.score | {key: invalid}
                    )
        with self.assertRaises(ValueError):
            audit.verify(self.obs, self.lock, self.truth, {})

    def test_mocked_report(self):
        pins = {k: str(k) for k in (8964, 8970, 8971)}
        with (
            patch.object(audit.old, "read", side_effect={8964: self.obs}.__getitem__),
            patch.object(audit.old, "labels", return_value=self.truth) as labels,
            patch.object(
                audit.data,
                "read",
                side_effect={8970: self.lock, 8971: self.score}.__getitem__,
            ),
            patch.object(audit.data, "PINS", pins),
        ):
            meta, outputs = audit.report()
        labels.assert_called_once_with(self.obs["seeds"])
        self.assertEqual(meta["run"], 8972)
        self.assertEqual(meta["sources"], list(pins.values()))
        eq(outputs["reproduced"], [True, True, True])
        for k in ("poolPass", "analyticPass"):
            eq(outputs[k], self.score[k])
