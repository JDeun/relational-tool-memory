"""Synthetic R9036 checks independent of the frozen model and scorer."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaycenterbank_verify as audit


def reference(pred, target):
    correct = pred == target
    counts = correct.reshape(3, 6, 32, 8).sum(-1)
    hits = counts.sum(-1)
    delta = hits[:, 1:2] - hits
    draws = np.random.default_rng(903505).integers(32, size=(4096, 32))
    samples = (counts[:, 1:2] - counts)[..., draws].sum(-1)
    ci = np.moveaxis(np.quantile(samples, [0.025, 0.975], axis=-1), 0, -1)
    wins = (delta >= 4) & (ci[..., 0] > 0)
    return {
        "hits": hits,
        "delta": delta,
        "ci": ci,
        "flips": (pred != pred[:1]).sum((2, 3)),
        "unique": np.asarray(wins[:2, [0, 2, 3]].all()),
        "robust": np.asarray(wins[1, 4] & (hits[0, 1] - hits[1, 1] <= 4)),
    }


class CenterBankVerifyTest(unittest.TestCase):
    def setUp(self):
        self.target = np.arange(256).reshape(64, 4) % 2
        self.pred = np.tile(self.target, (3, 6, 1, 1))
        # Four errors across four distinct clusters in each primary control.
        for arm in (0, 2, 3, 4):
            self.pred[:, arm, :8:2, 0] ^= 1

    def check(self):
        return audit.check(
            {"pred": self.pred}, self.target, reference(self.pred, self.target)
        )

    def test_thresholds_and_all_primary_controls(self):
        checked = self.check()
        self.assertTrue(checked["unique"])
        self.assertTrue(checked["robust"])
        self.assertEqual(checked["delta"][1, 4], 4)
        # A three-hit advantage fails even if the other comparisons pass.
        for state in (0, 1):
            for arm in (0, 2, 3):
                states = [0, 2] if state == 0 else [1]
                self.pred[states, arm, 0, 0] ^= 1
                with self.subTest(state=state, arm=arm):
                    self.assertFalse(self.check()["unique"])
                self.pred[states, arm, 0, 0] ^= 1

    def test_all_reports_and_translations_stay_paired(self):
        self.pred[1, [2, 4]] = self.target
        self.pred[1, [2, 4], :2] ^= 1
        checked = self.check()
        self.assertEqual(checked["delta"][1, 2], 8)
        self.assertEqual(checked["ci"][1, 2, 0], 0)
        self.assertFalse(checked["unique"])
        self.assertFalse(checked["robust"])

    def test_stale_hit_budget_and_flips(self):
        self.pred[1, 4, 8:28:2, 0] ^= 1
        self.pred[1, 1, :8:2, 0] ^= 1
        self.assertTrue(self.check()["robust"])
        self.pred[1, 1, 8, 0] ^= 1
        checked = self.check()
        self.assertGreater(checked["ci"][1, 4, 0], 0)
        self.assertEqual(checked["flips"][1, 1], 5)
        self.assertFalse(checked["robust"])

    def test_restoration_requires_all_decisions_even_at_equal_hits(self):
        self.pred[2, 3, [0, 1], 0] ^= 1
        with self.assertRaisesRegex(ValueError, "Restoration"):
            self.check()

    def test_corrupt_inputs_and_scores(self):
        expected = reference(self.pred, self.target)
        for bad in (self.pred[:, :1], self.pred.astype(np.float64), self.pred + 1):
            with self.assertRaisesRegex(ValueError, "binary int64"):
                audit.check({"pred": bad}, self.target, expected)
        for bad in (self.target[:, :1], self.target.astype(float), self.target - 1):
            with self.assertRaisesRegex(ValueError, "labels"):
                audit.check({"pred": self.pred}, bad, expected)
        with self.assertRaisesRegex(ValueError, "field"):
            audit.check({"pred": self.pred}, self.target, expected | {"extra": True})
        for key, value in expected.items():
            invalid = ~value if value.dtype.kind == "b" else value + 1
            with self.subTest(key=key), self.assertRaisesRegex(AssertionError, key):
                audit.check({"pred": self.pred}, self.target, expected | {key: invalid})

    def test_random_panel_and_report_provenance(self):
        rng = np.random.default_rng(77)
        self.pred[:2] ^= rng.integers(2, size=self.pred[:2].shape)
        self.pred[2] = self.pred[0]
        data = SimpleNamespace(
            PINS={k: str(k) for k in (9031, 9034, 9035)},
            REG="registration",
            labels=lambda: self.target,
            read={9034: {"pred": self.pred}, 9035: self.check()}.__getitem__,
        )
        with patch.dict("sys.modules", {"rtm_repair_memodaycenterbank_data": data}):
            meta, result = audit.report()
        self.assertEqual(meta["sources"], ["9031", "9034", "9035"])
        self.assertEqual(meta["registration"], data.REG)
        self.assertEqual(meta["run"], 9036)
        self.assertTrue(result["reproduced"])
