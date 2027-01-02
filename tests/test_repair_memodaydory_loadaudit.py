"""Audit the recovered grid with a rational interior violation and synthetic batches."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_loadaudit as audit
from rtm_repair_memodaydory_load import limits


class LoadAuditTest(unittest.TestCase):
    def test_strict_ends_still_miss_interior(self):
        # Relative cost exceeds 105% only when 3/4 < batch 2 weight < 4/5.
        rows = ((20, 4, 21, 20, 3, 20), (40, 2, 22, 20, 1, 20))
        x = limits(rows)
        self.assertEqual(
            x["maxBasisPoints"],
            {"positive": 10000, "accuracy": 10000, "cost": 5000, "peak": None},
        )
        self.assertEqual(x["firstCostFailure"]["bp"], 5001)
        self.assertEqual(x["firstCostFailure"]["q"], [1, 1, 0, 1])

    def test_grid_example_count_and_artifact_guards(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            with patch.object(audit, "examples", return_value=()):
                audit.capture(root)
            seal = audit.io.sha(root / "load.json")
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                audit.grid(root, seal)
            with self.assertRaises(ValueError):
                audit.grid(root, "wrong")
            with (
                self.assertRaises(FileExistsError),
                patch.object(audit, "examples", return_value=()),
            ):
                audit.capture(root)
        self.assertEqual(sum(1 for _ in audit.examples()), 65536)

    def test_synthetic_inputs(self):
        raw = {key: np.ones((30, 8), np.int64) for key in ("ns", "peak")}
        y = np.ones((30, 8, 4, 2), bool)
        y[20, :, 0, 0] = False
        entries = audit.compare(raw, y, 20)
        self.assertEqual(
            [e["paths"] for e in entries],
            [
                [24, 20],
                [24, 0],
                [24, 8],
                [24, 12],
                [24, 25],
                [12, 27],
                [8, 20],
                [14, 0],
            ],
        )
        self.assertEqual(entries[0]["uniform"], [True] * 4)
        self.assertEqual(entries[0]["batches"], [(1, 8, 1, 1, 7, 1)] * 8)
        json.dumps(entries, allow_nan=False)
        for k in (True, 0, 8, 12, 24):
            with self.assertRaises(ValueError):
                audit.compare(raw, y, k)
        with self.assertRaises(ValueError):
            audit.compare(raw, y[:29], 1)
        raw["peak"][0, 1] = 0
        with self.assertRaises(ValueError):
            audit.compare(raw, y, 1)

    def test_does_not_read_inputs_without_postchecks(self):
        with TemporaryDirectory() as d, self.assertRaises(FileNotFoundError):
            audit.physical(Path(d), "missing", "unverified")
