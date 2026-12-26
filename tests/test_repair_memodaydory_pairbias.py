"""Use only artificial paired scores; the physical runner remains isolated."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_pairbias as pair


class PairBias(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((12, 8, 4, 2), np.float32)
        self.x[:, :, :2] = [-3, -1]
        self.x[:, :, 2:] = [-1, -1.5]
        self.y = np.zeros((8, 4, 2), bool)
        self.y[:, :2, 1] = True
        self.flags = self.y[:, :, 1]
        self.lang = (np.indices(self.flags.shape)[0] % 2) == 0

    def test_metrics(self):
        d = pair.project(self.x)
        out = pair.grade(self.x, d, self.y, self.flags, self.lang)
        self.assertEqual([h[9] for h in out["hits"]], [48, 64, 48, 64, 32])
        self.assertTrue(out["secondaryPass"])
        self.assertFalse(out["aboveAdjustedControls"])

    def test_symmetry_and_near_ties(self):
        x = self.x
        x[1, 1, 0] = [0, 0]
        x[1, 1, 1] = [0, 1.0986]
        x[1, 1, 2] = [0, 1.0987]
        d = pair.project(x)
        np.testing.assert_array_equal(d[..., ::-1], pair.project(x[..., ::-1]))
        np.testing.assert_array_equal(d[1, 1, 1, :2], x[1, 1, :2])
        self.assertLess(d[1, 1, 1, 2, 0], 0)
        self.assertTrue(pair.grade(x, d, self.y, self.flags, self.lang)["verified"])

    def test_freeze_does_not_grade_or_overwrite(self):
        with (
            TemporaryDirectory() as t,
            patch.object(pair, "payload", return_value=(self.x, {"pulse": "example"})),
            patch.object(pair, "grade") as f,
        ):
            p = Path(t)
            pair.run("freeze", p, "example", p)
            f.assert_not_called()
            with self.assertRaises(FileExistsError):
                pair.run("freeze", p, "example", p)
            with self.assertRaises(ValueError):
                pair.run("verify", p, "example", p)
            seal = pair.io.sha(p / "pairbias.json")
            (p / "check.json").write_text(json.dumps({"seal": "wrong"}))
            with self.assertRaises(ValueError):
                pair.run("verify", p, "example", p, seal)
            f.assert_not_called()

    def test_invalid(self):
        self.x[0, 3, 2, 0] = np.inf
        with self.assertRaises(ValueError):
            pair.project(self.x)
