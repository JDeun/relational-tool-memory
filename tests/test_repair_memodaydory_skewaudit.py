"""Synthetic timing, schedule inversions, and post-verification guards."""

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import rtm_repair_memodaydory_skewaudit as sk


class TimingReplay(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.arrays = {
            "ns": np.full((20, 8), 100, np.int64),
            "peak": np.full((20, 8), 1000, np.int64),
            "order": np.tile(np.roll(np.arange(20, dtype=np.int64), -8), (8, 1)),
        }
        self.arrays["ns"][8] = 105
        self.arrays["peak"][8] = 1050
        self.arrays["ns"][1] = 101
        self.hits = [40] * 20
        self.hits[3] = 39
        self.direct = (1, 2, 3, 7)

    def calculate(self):
        return sk.sensitivity(**self.arrays, hits=self.hits, direct=self.direct)

    def test_exact_boundary_and_tied_leaders(self):
        report = self.calculate()
        self.assertEqual(report["directLeaders"], [2, 7, 1])
        self.assertEqual(report["bestDirect"], 2)
        self.assertEqual(set(report["comparisons"]), {"0", "6", "16", "1", "2", "7"})
        # Cyclic slot assignment gives 8 the first and 7 the last position.
        pair = report["comparisons"]["7"]
        self.assertTrue(pair["passesMeasured"])
        for mode in ("shared", "separate"):
            self.assertEqual(pair["total"][mode]["touch"], [1, 41])
            self.assertEqual(pair["total"][mode]["at1pct"], [1, 1])
            self.assertEqual(pair["total"][mode]["at5pct"], [-1, 1])
            self.assertEqual(pair["limit105"][mode]["touch"], [0, 1])
            self.assertEqual(pair["limit105"][mode]["at1pct"], [-1, 1])
        self.arrays["peak"][8, 2] += 1
        self.assertFalse(self.calculate()["comparisons"]["7"]["passesMeasured"])

    def test_same_time_not_same_cost_and_undefined(self):
        self.hits[8] = 42
        pair = self.calculate()["comparisons"]["7"]
        self.assertEqual(pair["perCorrect"]["shared"]["touch"], [0, 1])
        self.assertEqual(pair["limit105"]["shared"]["at1pct"], [-1, -1])
        self.hits[8] = 0
        empty = self.calculate()["comparisons"]["7"]
        self.assertIsNone(empty["limit105"])
        self.assertIsNone(empty["perCorrect"])
        self.assertFalse(empty["passesMeasured"])

    def test_malformed_schedule_and_archive(self):
        self.arrays["order"][0, 1] = 8
        with self.assertRaises(ValueError):
            self.calculate()
        (self.folder / "linear.json").write_text(json.dumps(sk.META))
        with (
            patch.object(
                sk.io, "load", return_value={"forms": np.zeros((26244, 3), np.int64)}
            ),
            self.assertRaises(ArithmeticError),
        ):
            sk.grid(self.folder, "not-a-digest")

    def test_postseal_order_and_primary_cost(self):
        saved = {"seal": "mock", "verified": True}
        replay = Mock(return_value=saved)
        modules = {
            "rtm_repair_memodaydory_parityaudit": SimpleNamespace(physical=replay),
            "rtm_repair_memodaydory_agree_score": SimpleNamespace(DIRECT=self.direct),
        }
        with (
            patch.dict(sys.modules, modules),
            patch.object(sk.io, "load", return_value=self.arrays),
        ):
            with self.assertRaises(FileNotFoundError):
                sk.physical(self.folder, "mock")
            (self.folder / "parity.json").write_text(json.dumps(saved))
            with self.assertRaises(ValueError):
                sk.physical(self.folder, "wrong")
            replay.assert_not_called()
            target = self.folder / "scores.json"
            scores = {"hits": self.hits, "cost": True, "bestDirect": 2}
            target.write_text(json.dumps(scores))
            self.assertTrue(sk.physical(self.folder, "mock")["verified"])
            target.write_text(json.dumps({**scores, "cost": False}))
            with self.assertRaises(ArithmeticError):
                sk.physical(self.folder, "mock")
            replay.return_value = {}
            with self.assertRaises(ValueError):
                sk.physical(self.folder, "mock")
