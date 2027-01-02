"""Synthetic replay cases for R8967. No experiment reads."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaymigration_verify as audit

eq = np.testing.assert_array_equal


def example():
    changed = np.tile(np.arange(64) % 2, (128, 1))
    source = np.indices((3, 128, 64)).sum(axis=0) % 2
    pred = np.repeat(source[:, :, None], 7, axis=2)
    # Shared meets each threshold exactly. Mixed falls short by one hit.
    for regime, fewer in ((0, 0), (1, 1)):
        pred[regime, :64, 5, 1] ^= 1
        pred[regime, : 64 - fewer, 6, 0] ^= 1
        pred[regime, : 32 - fewer, 2, 2] ^= 1
    # Independent meets the point thresholds but one world supplies all gains.
    pred[2, 0, 5:7, :] ^= 1
    pred[2, 0, 2, :32] ^= 1
    actions = np.tile([2, 3, 1], (3, 128, 7, 8, 1))
    actions[:, :, 1] = [0, 1, 1]
    actions[:, :, 3, :2] = [[2, 2, 4], [3, 4, 3]]
    actions[:, :, 4] = [7, 7, 7]
    actions[:, :, 6] = actions[:, :, 3]
    return (
        {"seeds": np.arange(128), "changed": changed},
        {"pred": pred, "prob": 0.125 + 0.75 * pred, "actions": actions},
        {"source": source},
    )


def expected(obs, lock, truth):
    correct = lock["pred"] == truth["source"][:, :, None]
    hits = correct.sum(-1)
    changed = (correct * obs["changed"][None, :, None]).sum(-1)
    repeats = np.tile([0, 8, 0, 2, 16, 0, 2], (3, 128, 1))
    brier = ((lock["prob"] - truth["source"][:, :, None]) ** 2).mean(-1)
    draws = np.random.default_rng(896404).integers(128, size=(4096, 128))
    ci = np.zeros((3, 7, 2))
    for regime in range(3):
        for arm in (2, 5, 6):
            gain = hits[regime, :, 3] - hits[regime, :, arm]
            ci[regime, arm] = np.percentile(gain[draws].mean(-1), [2.5, 97.5])
    return {
        "hits": hits,
        "changedHits": changed,
        "brier": brier,
        "repeatCalls": repeats,
        "meanHits": hits.mean(1),
        "meanBrier": brier.mean(1),
        "meanRepeat": repeats.mean(1),
        "delta": hits.mean(1)[:, 3:4] - hits.mean(1),
        "ci": ci,
        "poolPass": np.array([True, False, False]),
        "retryPass": np.array([True, False, False]),
    }


class MigrationAuditTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.score = expected(*example())

    def setUp(self):
        self.obs, self.lock, self.truth = example()

    def check(self):
        return audit.verify(self.obs, self.lock, self.truth, self.score)

    def test_thresholds_and_paired_intervals(self):
        result = self.check()
        eq(result["delta"][0, [5, 6, 2]], [0.5, 0.5, 0.25])
        eq(result["delta"][1, [5, 6, 2]], [0.5, 63 / 128, 31 / 128])
        eq(result["ci"][2, [5, 6, 2], 0], 0)
        eq(result["poolPass"], [True, False, False])
        eq(result["retryPass"], [True, False, False])

    def test_repeats_are_local_and_brier_uses_probabilities(self):
        result = self.check()
        eq(result["repeatCalls"][2, 7], [0, 8, 0, 2, 16, 0, 2])
        eq(result["changedHits"][0, 0, [5, 6]], [31, 32])
        eq(result["brier"][2, 0, [3, 5]], [0.125**2, 0.875**2])

    def test_invalid_observations_and_decisions(self):
        for key, value in (
            ("prob", np.nan),
            ("prob", 1.00001),
            ("prob", -0.01),
            ("pred", 2),
            ("actions", -1),
            ("actions", 8),
            ("changed", 2),
            ("source", 2),
        ):
            with self.subTest(key=key, value=value):
                obs, lock, truth = example()
                (obs | lock | truth)[key].flat[0] = value
                with self.assertRaisesRegex(ValueError, key):
                    audit.verify(obs, lock, truth, self.score)

    def test_reject_corrupt_counts_and_gates(self):
        for key, value in self.score.items():
            with self.subTest(key=key):
                bad = ~value if value.dtype.kind == "b" else value + 1
                with self.assertRaisesRegex(AssertionError, key):
                    audit.verify(
                        self.obs, self.lock, self.truth, self.score | {key: bad}
                    )
        with self.assertRaises(ValueError):
            audit.verify(self.obs, self.lock, self.truth, {})

    def test_mocked_report(self):
        source = {8964: self.obs, 8965: self.lock, 8966: self.score}
        with (
            patch.object(audit.data, "read", side_effect=source.__getitem__),
            patch.object(audit.data, "labels", return_value=self.truth) as labels,
            patch.object(audit.data, "PINS", {k: str(k) for k in source}),
        ):
            meta, checked = audit.report()
        labels.assert_called_once_with(self.obs["seeds"])
        self.assertEqual(meta["run"], 8967)
        self.assertEqual(meta["sources"], list(map(str, source)))
        eq(checked["reproduced"], [True, True, True])
        for k in ("poolPass", "retryPass"):
            eq(checked[k], self.score[k])
