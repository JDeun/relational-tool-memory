"""Synthetic independent audits of stream-level gains and abstained addresses."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaytrail_score as score
import rtm_repair_memodaytrail_verify as audit

eq = np.testing.assert_array_equal


class TrailAuditTest(unittest.TestCase):
    def setUp(self):
        self.source = np.zeros((128, 36, 64), dtype=np.int64)
        asked = (np.arange(64)[None, None] + np.arange(36)[None, :, None]) % 8 < 3
        p = np.full((128, 36, 5, 64), 0.125)
        p[:, :, 0] = 0.0
        self.lock = {
            "prob": p,
            "asked": np.broadcast_to(asked, self.source.shape).copy(),
        }

    def check(self):
        return audit.check(
            self.lock, self.source, score.summarize(self.lock, self.source)
        )

    def test_phase_boundaries_and_unasked_confidence(self):
        p = self.lock["prob"][:32, :, 0]
        p[:, :3] = 0.25
        p[:, 3:9] = 0.5
        p[:, 9:12] = 0.125
        p[:, 21:24] = np.where(self.lock["asked"][:32, 21:24], 1, 0.5)
        p[:, 33:36] = 0.25
        result = self.check()
        eq(result["first"][0, :, 0], [0.25**2, 0, 0])
        eq(result["last"][0, :, 0], [0.125**2, (24 + 40 * 0.25) / 64, 0.25**2])
        eq(result["phases"][0, 0, 0], (0.25**2 + 2 * 0.5**2 + 0.125**2) / 4)
        eq(result["confidence"][0, :, 0], [0.375, 0, 0.25])
        self.assertTrue(result["recovery"])
        p[:, 33:36] = 0.5
        self.assertFalse(self.check()["recovery"])

    def test_only_first_96_streams_contribute_to_gain(self):
        p = self.lock["prob"]
        p[96:, :, 0] = 1.0
        p[96:, :, 1:] = 0.0
        result = self.check()
        eq(result["brier"][3], [1, 0, 0, 0, 0])
        eq(result["gain"], [0, 1 / 64, 1 / 64, 1 / 64, 1 / 64])
        eq(result["ci"][:, 0], result["gain"])
        self.assertTrue(result["passed"])
        self.assertTrue(result["strong"])
        self.assertFalse(result["recovery"])

    def test_both_control_groups_and_positive_lower_bound(self):
        p = self.lock["prob"]
        p[:96, :, 4] = 0.0223
        result = self.check()
        self.assertTrue(result["passed"])
        self.assertFalse(result["strong"])
        p[:96, :, 4] = 0.0224
        self.assertTrue(self.check()["strong"])
        p[1:96, :, 2] = 0.0
        p[0, :, 2] = 1.0
        result = self.check()
        eq(result["gain"][2], 1 / 96)
        eq(result["ci"][2, 0], 0)
        self.assertFalse(result["passed"])
        self.assertFalse(result["strong"])

    def test_choice_tolerance_and_invalid_inputs(self):
        p = self.lock["prob"]
        p[:, :, 4, 0] = 0.5 + 1e-12
        p[:, :, 4, 1] = 0.5 + 2e-12
        result = self.check()
        eq(result["hits"][:, 4], 63)
        for key, value in (("prob", np.nan), ("prob", -1), ("asked", False)):
            with self.subTest(key=key, value=value):
                invalid = self.lock[key].copy()
                invalid.flat[0] = value
                with self.assertRaises(ValueError):
                    audit.check(self.lock | {key: invalid}, self.source, result)
        self.source.flat[0] = 2
        with self.assertRaises(ValueError):
            audit.check(self.lock, self.source, result)

    def test_recount_random_trajectories_and_mocked_report(self):
        rng = np.random.default_rng(261)
        p = self.lock["prob"]
        p[:] = rng.uniform(size=p.shape)
        self.source[:] = rng.integers(2, size=self.source.shape)
        expected = score.summarize(self.lock, self.source)
        panels = {
            9019: {"seeds": np.arange(128 * 36).reshape(128, 36)},
            9021: self.lock,
            9022: expected,
        }
        with (
            patch.object(audit.data, "read", side_effect=panels.__getitem__),
            patch.object(audit.data, "PINS", {k: str(k) for k in panels}),
            patch.object(audit.data, "labels", return_value=self.source) as labels,
        ):
            meta, out = audit.report()
            labels.assert_called_once_with(panels[9019]["seeds"])
            self.assertEqual(meta["run"], 9023)
            self.assertEqual(meta["sources"], list(map(str, panels)))
            eq(out["reproduced"], True)
            for key in ("passed", "strong", "recovery"):
                eq(out[key], expected[key])
        for key, value in expected.items():
            with self.subTest(key=key):
                bad = ~value if value.dtype.kind == "b" else value + 1
                with self.assertRaisesRegex(AssertionError, key):
                    audit.check(self.lock, self.source, expected | {key: bad})
