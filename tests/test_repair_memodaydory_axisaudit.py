"""Exercise the signed final-readout audit without any real Dory measurements."""

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import rtm_repair_memodaydory_axis as axis
import rtm_repair_memodaydory_axisaudit as audit


class SealedReadoutTest(unittest.TestCase):
    def setUp(self):
        td = TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name)
        audit.capture(self.root)
        self.seal = audit.io.sha(self.root / "axis.json")

    def test_grid_and_damaged_capture(self):
        result = audit.grid(self.root, self.seal)
        self.assertEqual(
            result["subsets"]["joint"], {"feasible": 228, "patterns": 4096}
        )
        self.assertEqual(result["subsets"]["immediate"], result["subsets"]["delayed"])
        self.assertEqual(
            sum(result["byOrder"]),
            sum(
                2 * (len({0, c, a, -a, b, -b}) + 1) ** 2 - 4
                for a, b, c in result["ranks"]
            ),
        )
        with self.assertRaises(FileExistsError):
            audit.capture(self.root)
        with self.assertRaises(ValueError):
            audit.grid(self.root, "other")
        raw = self.root / "axis.npz"
        raw.write_bytes(raw.read_bytes() + b"?")
        with self.assertRaises(ValueError):
            audit.grid(self.root, self.seal)

    def test_conflicting_directions_and_partial_signs(self):
        order, table = audit.verify(self.root, self.seal)
        scores = -np.ones((30, 8, 4, 2), np.float32)
        scores[11, 1, 3, 1] = 1
        scores[26, 1, 3, 0] = 1e-6
        result = axis.describe(scores, order, table)
        self.assertEqual(result["joint"]["exact"]["impossible"], [7])
        self.assertEqual(result["joint"]["sensitivity"]["commonMisses"], 0)
        self.assertEqual(result["joint"]["sensitivity"]["unknown"], 1)
        for key in ("immediate", "delayed"):
            self.assertEqual(result[key]["exact"]["commonMisses"], 0)
        scores[26, 1, 3, 0] = 0
        self.assertEqual(
            axis.describe(scores, order, table)["joint"]["exact"]["localMisses"], 0
        )
        scores[26, 1, 3, 0] = np.nan
        with self.assertRaises(ValueError):
            axis.describe(scores, order, table)

    def test_block_before_independent_checks(self):
        folder = self.root / "toy"
        folder.mkdir()
        (self.root / "grid.json").write_text(
            json.dumps(audit.grid(self.root, self.seal))
        )
        for name in ("scores", "check", "detail"):
            (folder / (name + ".json")).write_text("{}")
        fake = Mock(return_value={"seal": "observations"})
        with (
            patch.object(audit, "ROOT", self.root),
            patch.dict(
                sys.modules,
                {"rtm_repair_memodaydory_holdback_score": SimpleNamespace(report=fake)},
            ),
        ):
            with self.assertRaises(ValueError):
                audit.physical(folder, "observations", self.seal)
            fake.assert_not_called()
            (folder / "check.json").write_text(
                json.dumps({"seal": "observations", "reproduced": True})
            )
            (folder / "detail.json").write_text(
                json.dumps({"seal": "observations", "extra": 0})
            )
            with self.assertRaisesRegex(ValueError, "replay"):
                audit.physical(folder, "observations", self.seal)
            (folder / "detail.json").write_text(json.dumps({"seal": "observations"}))
            scores = np.zeros((30, 8, 4, 2), np.float32)
            orig = audit.io.load

            def toy(path, seal):
                if path == folder / "holdback.json":
                    return {"scores": scores}
                return orig(path, seal)

            with patch.object(audit.io, "load", side_effect=toy):
                info = audit.physical(folder, "observations", self.seal)
            self.assertEqual(info["subsets"]["joint"]["sensitivity"]["unknown"], 384)
