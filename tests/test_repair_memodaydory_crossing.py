"""End-to-end synthetic controls on a different seed and corrupt toy traces."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_crossing as study


@unittest.skipIf(torch is None, "requires torch")
class Study(unittest.TestCase):
    def test_altered_trace(self):
        values = {
            k: np.zeros(1, bool if k in study.KEYS[:3] else np.float32)
            for k in study.KEYS
        }
        with self.assertRaises(ValueError):
            study.audit({}, values, values, 2e-5)
        other = {k: v.copy() for k, v in values.items()}
        other["bits"][0] = True
        other["signal"][0] = -0.0
        result = study.audit(values, other, other, 2e-5)
        self.assertFalse(result["validated"])
        self.assertFalse(result["repeat"]["signal"])
        self.assertTrue(result["dense"]["signal"])
        self.assertEqual(result["errors"]["bits"], 1)

    def test_mock_collection_and_verification(self):
        with (
            TemporaryDirectory() as folder,
            patch.object(study, "SEED", 733),
            patch.object(study, "CASES", 2),
            patch.object(study, "ENDS", (43, 50)),
        ):
            path = Path(folder) / "toy.json"
            study.collect(path)
            with self.assertRaises(FileExistsError):
                study.collect(path)
            with self.assertRaises(ValueError):
                study.score(path, "0" * 64)
            sha = study.io.sha(path)
            result = study.score(path, sha)
            self.assertEqual(result["seal"], sha)
            for report in result["reports"].values():
                self.assertTrue(report["audit"]["validated"])
                self.assertTrue(report["effect"]["validated"])
                self.assertEqual(report["effect"]["cases"], 2)
