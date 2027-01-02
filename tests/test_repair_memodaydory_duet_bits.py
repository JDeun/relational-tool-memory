"""Tiny artificial patterns expanded to the public format, without saved data."""

import json
import unittest
from math import log

import numpy as np
import rtm_repair_memodaydory_duet_bits as replay


class Decisions(unittest.TestCase):
    def setUp(self):
        self.raw = {}
        self.targets = [0, 1] * 384
        for seed in ("991001", "991002"):
            for arm in replay.ARMS:
                self.raw[seed + "_" + arm] = np.zeros(1536, dtype=np.float64)
            self.raw[seed + "_posterior"] = np.repeat(self.targets, 2).astype(
                np.float64
            )
            for marker in ("hashA", "hashB"):
                self.raw[seed + "_" + marker] = np.arange(32, dtype=np.uint8)
        self.raw["private_extra"] = np.array([np.nan])

    def test_inclusive_thresholds(self):
        v = log(3.0)
        self.raw["991001_chosen"][:6] = [
            np.nextafter(-v, -np.inf),
            -v,
            -0.0,
            0.0,
            v,
            np.nextafter(v, np.inf),
        ]
        self.raw.pop("991001_hashA")
        result = replay.decide(self.raw)
        self.assertEqual(set(result), {"991001", "991002"})
        self.assertEqual(set(result["991001"]), set(replay.ARMS))
        self.assertEqual(result["991001"]["chosen"]["bits"][:6], "000011")
        self.assertEqual(result["991001"]["chosen"]["defer"][:6], "011110")
        self.assertEqual(result["991002"]["chosen"]["bits"], "0" * 1536)
        self.assertEqual(
            result["991002"]["posterior"], {"bits": "0011" * 384, "defer": "0" * 1536}
        )
        self.assertNotIn("private_extra", json.dumps(result))

    def test_scoring(self):
        self.raw["991001_chosen"][:] = np.tile(
            [-log(3.0), -log(3.0), log(3.0), log(3.0)], 384
        )
        self.raw["991001_restored"] = self.raw["991001_chosen"].copy()
        self.raw["991001_folded"] = self.raw["991001_chosen"].copy()
        self.raw["991001_folded"][0] += 0.125
        self.raw["991001_tangent"] = self.raw["991001_chosen"].copy()
        self.raw["991001_tangent"][0] += 2.0
        self.raw["991002_plain"][:] = np.tile([1e4, -1e4], 768)
        decisions = replay.decide(self.raw)
        with np.errstate(all="raise"):
            report = replay.scores(self.raw, self.targets, decisions)
        json.dumps(report, allow_nan=False)
        a = report["991001"]
        self.assertTrue(a["restored"])
        self.assertEqual(a["foldError"], 0.125)
        self.assertEqual(a["tangentError"], 2.0)
        self.assertEqual(a["foldBitChanges"], 0)
        self.assertEqual(a["tangentBitChanges"], 1)
        self.assertEqual(set(a["brier"]), set(replay.ARMS))
        self.assertAlmostEqual(a["brier"]["chosen"], 1 / 16)
        self.assertEqual(a["brier"]["posterior"], 0)
        self.assertEqual(a["brier"]["zero"], 0.25)
        self.assertEqual(report["991002"]["brier"]["plain"], 0.5)

    def test_replay_is_bitwise(self):
        d = replay.decide(self.raw)
        self.raw["991001_hashA"][10] ^= 1
        self.raw["991002_restored"][12] = -0.0
        r = replay.scores(self.raw, self.targets, d)
        self.assertFalse(r["991001"]["restored"])
        self.assertFalse(r["991002"]["restored"])
        self.assertTrue(r["991001"]["scoreRestored"])
        self.assertTrue(r["991002"]["stateRestored"])

    def test_tampering(self):
        for name in ("bits", "defer"):
            d = replay.decide(self.raw)
            s = d["991002"]["single"][name]
            d["991002"]["single"][name] = s[1:] + str(1 - int(s[0]))
            with self.assertRaises(ValueError):
                replay.scores(self.raw, self.targets, d)

    def test_bad_targets_or_state(self):
        d = replay.decide(self.raw)
        for y in (
            self.targets[:-1],
            self.targets + [1],
            tuple(self.targets),
            [True] * 768,
            [2] * 768,
            [0.0] * 768,
        ):
            with self.assertRaises(ValueError):
                replay.scores(self.raw, y, d)
        for bad in (
            np.zeros(31, dtype=np.uint8),
            np.zeros(32),
            np.zeros((1, 32), dtype=np.uint8),
        ):
            with self.assertRaises(ValueError):
                replay.scores({**self.raw, "991002_hashB": bad}, self.targets, d)

    def test_bad_vectors(self):
        for bad in (
            np.zeros(1535),
            np.zeros((1, 1536)),
            np.zeros(1536, np.float32),
            np.full(1536, np.inf),
            np.full(1536, np.nan),
            [0] * 1536,
        ):
            with self.assertRaises(ValueError):
                replay.decide({**self.raw, "991002_zero": bad})
        with self.assertRaises(ValueError):
            replay.decide({**self.raw, "991001_posterior": np.full(1536, 0.5)})
        self.raw.pop("991002_memory")
        with self.assertRaises(ValueError):
            replay.decide(self.raw)
