"""Synthetic bridge traces only. No panel questions, labels or predictions."""

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_bridge_detail as audit


def fixture():
    raw = {k: np.zeros((12, 8, 8), bool) for k in ("bits", "strong", "sent")}
    raw.update(
        {k: np.zeros((12, 8, 8), np.float32) for k in ("tail", "final", "orientation")}
    )
    raw.update({k: np.zeros((12, 8, 4), np.float32) for k in ("gate", "raw")})
    raw.update({k: np.zeros((8, 4), bool) for k in audit.FLAGS})
    raw["ns"] = np.ones((3, 12, 8), np.int64)
    raw["ns"][:, 0] *= 2
    layout = np.arange(32, dtype=np.int64).reshape(8, 4)
    raw["numeric"] = layout % 4 < 2
    raw["signal"] = layout % 4 != 1
    raw["near"] = layout % 8 == 0
    raw["boundary"] = layout % 8 == 1
    raw["shared"] = layout % 8 == 4

    h = np.zeros((12, 8, 8, 2), np.float32)
    # Tiny x coordinates are lost on adding the write to pair 0.
    h[:, 0, :6] = [[1e-10, 0.5], [-1e-10, 0.5], [-1, 0], [0, -1], [1, 0], [0, 1]]
    # Default is a strong pair with a positive dot product and negative gate.
    h[:, 1:, :, 0] = 1
    h[:, 0, 6:, 0] = 1
    raw["h42"] = h
    raw["delta"] = np.zeros_like(h)
    raw["delta"][2, 0, :2, 0] = [0.00625, -0.00625]
    theta = np.array([0.25, 0, 0], np.float32)
    relation = np.array([0, 0.5, 0, 0, 0, -0.25], np.float32)
    raw["orientation"][2] = 0.25
    raw["orientation"][2, 0, :6] = [5e-11, -5e-11, -0.25, 0, 0.25, 0]
    raw["strong"][2] = np.abs(raw["orientation"][2]) >= 0.25
    raw["sent"][2, 0, 3] = True
    raw["raw"][2] = -0.25
    raw["raw"][2, 0, :3] = [0.25, -0.25 - 0.5**1.5, -0.25 + 0.5**1.5]
    raw["gate"][2] = raw["raw"][2]
    raw["gate"][2, 0, 2] = 0
    raw["tail"][2, 0, 0] = raw["final"][2, 0, 0] = 1
    raw["bits"][:] = raw["orientation"][2] > 0
    # Candidate gains endpoint 0 and loses endpoint 1 against arm 3.
    raw["bits"][3, 0, :2] = [False, True]
    yes = raw["bits"][2].reshape(8, 4, 2).copy()
    yes[0, 0, 1] = True
    return raw, yes, layout, relation, theta


class BridgeDetail(unittest.TestCase):
    def test_slices_and_pair_accounting(self):
        args = fixture()
        result = audit.detail(*args)
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        self.assertEqual(result["hits"], [63] * 12)
        self.assertEqual(result["bestDirect"], 3)
        self.assertEqual(result["writtenPairs"], [[0, 0]])
        self.assertEqual(
            result["pairs"][0]["vs3"], {"arm": 3, "fixed": [0], "lost": [1], "net": 0}
        )
        self.assertEqual(result["pairs"][0]["vsBest"], result["pairs"][0]["vs3"])
        self.assertFalse(result["pairs"][0]["gateCorrect"])
        self.assertTrue(result["pairs"][1]["gateCorrect"])
        self.assertIsNone(result["pairs"][2]["gateCorrect"])
        self.assertEqual(len(result["pairs"]), 32)
        self.assertEqual(len(result["situations"]), 8)
        cells = result["cells"]
        all_rows = cells["overall"]
        self.assertEqual(all_rows["active"], 31)
        self.assertEqual(all_rows["abstain"], 1)
        self.assertEqual(all_rows["strong"], 60)
        self.assertEqual(all_rows["sent"], 1)
        self.assertEqual(all_rows["pending"], 3)
        self.assertEqual(all_rows["polarityRows"], 2)
        self.assertEqual(all_rows["polarityCorrect"], 1)
        self.assertEqual(all_rows["fixed"][3], 1)
        self.assertEqual(all_rows["lost"][3], 1)
        for names in (
            audit.FAMILIES,
            ("en", "ko"),
            ("numeric", "category"),
            ("signal", "noSignal"),
            ("gateRight", "gateWrong", "abstain"),
        ):
            self.assertEqual(sum(cells[k]["pairs"] for k in names), 32)
            self.assertEqual(sum(cells[k]["hits"][2] for k in names), 63)
        self.assertEqual([cells[k]["pairs"] for k in audit.FAMILIES], [8] * 4)
        self.assertEqual(cells["near"]["pairs"], 4)
        self.assertEqual(cells["boundary"]["pairs"], 4)
        self.assertEqual(cells["shared"]["pairs"], 4)

    def test_strict_best_and_restoration(self):
        args = fixture()
        raw = args[0]
        raw["bits"][11, 0, 1] = True
        raw["ns"][:, 11] = np.iinfo(np.int64).max
        result = audit.detail(*args)
        self.assertEqual(result["totalNs"][11], 24 * int(np.iinfo(np.int64).max))
        self.assertEqual(result["bestDirect"], 11)
        self.assertEqual(result["pairs"][0]["vsBest"]["lost"], [1])
        states = result["states"]
        self.assertFalse(states["naiveExact"])
        self.assertEqual(states["changedComponents"], 2)
        self.assertTrue(states["correctedExact"] and states["reappliedExact"])
        heads = states["headsFP64"]
        self.assertEqual(heads["orientation"]["naiveSignChanges"], 1)
        for name in ("orientation", "relation"):
            self.assertTrue(
                heads[name]["correctedExact"] and heads[name]["reappliedExact"]
            )

    def test_malformed(self):
        for field, index, value in (
            ("ns", (0, 0, 0), 0),
            ("strong", (2, 0, 2), False),
            ("sent", (2, 0, 3), False),
            ("raw", (2, 1, 1), 0.5),
            ("gate", (2, 0, 0), 0.0),
            ("orientation", (2, 0, 0), 0.7),
            ("delta", (2, 0, 2, 0), 0.1),
            ("h42", (0, 0, 0, 0), -1.0),
            ("bits", (2, 0, 5), True),
            ("tail", (2, 0, 0), np.nan),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                args = fixture()
                args[0][field][index] = value
                audit.detail(*args)

    def test_seal_and_readout(self):
        raw, yes, layout, relation, theta = fixture()
        # Stub out the whole panel module, including both the seed and target function.
        fake = SimpleNamespace(
            TEST=9, targets=lambda _: (yes,), design=lambda _: (None, layout)
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(sys.modules, {"rtm_repair_memodaydory_bridge_prepare": fake}),
        ):
            folder = Path(tmp)
            file = folder / "readout.npz"
            np.savez(file, relation=relation, orientation=theta)
            digest = hashlib.sha256(file.read_bytes()).hexdigest()
            np.savez(folder / "bridge.npz", **raw)
            path = folder / "bridge.json"
            path.write_text(
                json.dumps(
                    {
                        "raw": hashlib.sha256(
                            path.with_suffix(".npz").read_bytes()
                        ).hexdigest(),
                        "questions": audit.QUESTIONS,
                        "weight": digest,
                        "direct": list(audit.DIRECT),
                    }
                )
            )
            seal = hashlib.sha256(path.read_bytes()).hexdigest()
            with patch.object(audit, "READOUT", digest):
                with self.assertRaises(ValueError):
                    audit.report(folder, file)
                explicit = audit.report(folder, file, seal)
                (folder / "check.json").write_text(json.dumps({"seal": seal}))
                self.assertEqual(audit.report(folder, file), explicit)
                with self.assertRaises(ValueError):
                    audit.report(folder, file, "bad")
                file.write_bytes(b"corrupted readout")
                with self.assertRaises(ValueError):
                    audit.report(folder, file, seal)
