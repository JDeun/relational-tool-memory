"""Exercise the comparison using a known direct control, with no new model evidence."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import rtm_carry_utility_internal as study


class UtilityComparison(unittest.TestCase):
    def test_missing_model(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(study.timing, "read", side_effect=RuntimeError),
        ):
            for m in study.MODELS[:2]:
                (Path(folder) / f"r1600-{m}.json.gz").touch()
            with self.assertRaises(AssertionError):
                study.prepare(Path(folder))
        with self.assertRaises(AssertionError):
            study.report({"models": {}, "proofs": {}})

    def test_control_cannot_win_against_itself(self):
        control = study.b.fresh.read(study.study.PATH)["models"][study.study.PRIMARY]
        doc = {
            "models": dict.fromkeys(study.MODELS, control),
            "proofs": {m: {"valid": True, "ordinary": True} for m in study.MODELS},
        }
        report = study.report(doc)
        self.assertFalse(report["pass"])
        for row in report["models"].values():
            self.assertEqual(row["controls"], 233)
            self.assertEqual(row["paired"]["matchedDirect"]["all"]["mean"], 0.0)
            for v in row["panels"].values():
                self.assertAlmostEqual(v["margins"]["r1598_bilinear_weighted"], 0.0)
                self.assertFalse(v["pass"])
