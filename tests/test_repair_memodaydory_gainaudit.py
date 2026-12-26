"""Test the ordering guard and reachability diagnostics only on fabricated data."""

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import rtm_repair_memodaydory_gain as gain


class PairedAudit(unittest.TestCase):
    def test_outside_change(self):
        scores = np.ones((16, 8, 4, 2), np.float32)
        truth = np.ones((8, 4, 2), bool)
        scores[:, :, :, 1] = -1
        scores[8, 0, 0] = [-1, 1]
        scores[10, 0, 0] = [1, 1]
        scores[12, 0, 0] = [-1, -1]
        for row in gain.audit(scores, truth):
            self.assertEqual(
                row["bounds"],
                dict.fromkeys(("zero", "constant", "monotone", "free"), 32),
            )
            self.assertEqual(row["outside"]["8"], {"pairs": 1, "fixed": 1, "lost": 1})
            self.assertEqual(row["outside"]["10"], {"pairs": 1, "fixed": 1, "lost": 0})
            self.assertEqual(row["outside"]["12"], {"pairs": 1, "fixed": 0, "lost": 1})
            self.assertEqual(row["outside"][str(row["direct"])]["pairs"], 0)

    def test_requires_restored_primary(self):
        p = Path(self.enterContext(TemporaryDirectory()))
        primary, targets = Mock(), Mock()
        self.enterContext(
            patch.dict(
                sys.modules,
                {
                    "rtm_repair_memodaydory_contrast_score": SimpleNamespace(
                        report=primary
                    ),
                    "rtm_repair_memodaydory_contrast_prepare": SimpleNamespace(
                        TEST="mock"
                    ),
                    "rtm_repair_memodaydory_mistake_prepare": SimpleNamespace(
                        targets=targets
                    ),
                },
            )
        )
        (p / "check.json").write_text(json.dumps({"seal": "toy", "reproduced": True}))
        detail = {"seal": "toy", "crossing": {"restored": False}}
        (p / "detail.json").write_text(json.dumps(detail))
        with self.assertRaises(ValueError):
            gain.report(p, "toy")
        primary.assert_not_called()
        detail["crossing"]["restored"] = True
        (p / "detail.json").write_text(json.dumps(detail))
        with self.assertRaises(ValueError):
            gain.report(p, "alien")
        primary.return_value = {}
        with self.assertRaises(ValueError):
            gain.report(p, "toy")
        targets.assert_not_called()
        primary.return_value = detail
        targets.return_value = (np.ones((8, 4, 2), bool),)
        with patch.object(
            gain.io, "load", return_value={"scores": np.ones((16, 8, 4, 2), np.float32)}
        ):
            self.assertTrue(gain.report(p, "toy")["verified"])
        targets.assert_called_once_with("mock")
