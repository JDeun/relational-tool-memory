"""Hand-constructed bridge timing traces without model inputs or targets."""

import hashlib
import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import rtm_repair_memodaydory_bridge_phase as phase


def synthetic():
    n = (3, 12, 8)
    raw = {
        "ns": np.full(n, 60, dtype=np.int64),
        "baseline": np.full(n, 80, dtype=np.int64),
        "peak": np.full(n, 170, dtype=np.int64),
        "phase": np.full((3, 8, 7, 4), -1, dtype=np.int64),
        "strong": np.zeros((12, 8, 8), dtype=bool),
        "sent": np.zeros((12, 8, 8), dtype=bool),
    }
    raw["ns"][:, 2] = 50
    raw["peak"][:, 2, 0] = 200
    raw["baseline"][:, 2, 0] = 160
    for i, arm in enumerate((0, 2, 3)):
        for b, count in enumerate((8, 0, 5, 4, 1, 3, 6, 7)):
            count = 8 if arm == 0 else count
            raw["strong"][arm, b, : 8 - count] = True
            if count <= 6:
                raw["strong"][arm, b, 1] = False
                raw["sent"][arm, b, 1] = True
            for k, ns in enumerate((0, 20, 30, 40, 45, 60, 70)):
                if k == 4 and count in (0, 8) or k == 5 and not count:
                    continue
                high = 100 if k < 2 else 140
                if b == 1 and k >= 1:
                    high = 150
                elif b == 2 and k >= 4:
                    high = 170
                elif b >= 3 and k >= 5:
                    high = 200
                raw["phase"][i, b, k] = [8 if k < 3 else count, ns, 80 + k, high]
    return raw


class BridgePhase(unittest.TestCase):
    def test_boundaries_and_process_maxima(self):
        result = phase.evaluate(synthetic())
        info = result["profiles"]["2"]
        full, empty, part, *_ = info["batches"]
        self.assertNotIn("gathered", full["elapsedNs"])
        self.assertNotIn("gathered", empty["elapsedNs"])
        self.assertNotIn("tail", empty["elapsedNs"])
        self.assertEqual([a["suffixNs"] for a in (full, empty, part)], [20, 0, 15])
        self.assertEqual([a["cleanupNs"] for a in (full, empty, part)], [10, 30, 10])
        self.assertEqual(part["gatherNs"], 5)
        self.assertEqual(part["kept"], 5)
        self.assertEqual(full["maxSuffixPeakSavingBytes"], 0)
        self.assertEqual(part["maxPost42PeakSavingBytes"], 30)
        self.assertEqual(part["maxSuffixPeakSavingBytes"], 0)
        self.assertEqual(part["peakFirstObserved"], "gathered")
        summary = info["summary"]
        self.assertEqual(summary["kept"], 34)
        self.assertEqual(summary["peakFirstObservedCounts"]["tail"], 5)
        self.assertEqual(summary["peakFirstObservedCounts"]["before42"], 1)
        self.assertEqual(summary["prefixShare"], 3 / 7)
        self.assertEqual(summary["suffixShare"], 110 / 560)
        self.assertEqual(summary["maxPost42TimeSavingNs"], 320)
        self.assertEqual(summary["maxSuffixTimeSavingNs"], 110)
        self.assertEqual(summary["maxPost42PeakSavingBytes"], 50)
        self.assertEqual(summary["maxSuffixPeakSavingBytes"], 30)
        self.assertEqual(summary["maxPost42ExtraSavingBytes"], 50)
        self.assertEqual(
            summary["totalNs"],
            sum(
                summary[k]
                for k in (
                    "prefixThrough42Ns",
                    "selectionNs",
                    "gatherNs",
                    "suffixNs",
                    "cleanupNs",
                )
            ),
        )
        self.assertEqual(result["profiles"]["0"]["summary"]["kept"], 64)
        self.assertEqual(result["primaryByArm"][2]["peakBytes"], [200] * 3)
        self.assertEqual(result["primaryByArm"][2]["extraBytes"], [90] * 3)
        self.assertEqual(info["profileMinusPrimary"]["totalNs"], [160] * 3)
        self.assertEqual(result["primarySavingsOf2Against"]["0"]["totalNs"], [80] * 3)
        self.assertEqual(
            result["primarySavingsOf2Against"]["3"]["peakBytes"], [-30] * 3
        )
        json.dumps(result, allow_nan=False)

    def test_skipped_required_and_malformed_measurements(self):
        for index, value in (
            ((0, 0, 4, 0), 8),
            ((2, 1, 5, 1), 0),
            ((2, 2, 4, 2), -1),
            ((0, 0, 0, 1), 1),
            ((1, 1, 3, 0), 1),
            ((1, 3, 6, 1), 0),
            ((0, 0, 1, 3), 90),
            ((0, 0, 0, 2), 0),
            ((1, 5, 5, 0), 8),
        ):
            bad = synthetic()
            bad["phase"][index] = value
            with self.subTest(index=index), self.assertRaises(ValueError):
                phase.evaluate(bad)

    def test_shape_dtypes_and_inconsistent_masks(self):
        for name in phase.SHAPES:
            bad = synthetic()
            bad[name] = bad[name][1:]
            with self.assertRaises(ValueError):
                phase.evaluate(bad)
            bad = synthetic()
            bad[name] = bad[name].astype(np.float64)
            with self.assertRaises(ValueError):
                phase.evaluate(bad)
        for name, idx, v in (
            ("strong", (0, 0, 0), True),
            ("sent", (2, 2, 1), False),
            ("sent", (3, 3, 0), True),
            ("ns", (0, 10, 6), 0),
            ("peak", (1, 2, 7), 30),
        ):
            bad = synthetic()
            bad[name][idx] = v
            with self.assertRaises(ValueError):
                phase.evaluate(bad)

    def test_verified_synthetic_cli(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            archive = folder / "bridge.npz"
            np.savez(archive, **synthetic())
            manifest = folder / "bridge.json"
            manifest.write_text(
                json.dumps({"raw": hashlib.sha256(archive.read_bytes()).hexdigest()})
            )
            seal = hashlib.sha256(manifest.read_bytes()).hexdigest()
            outputs = []
            for _ in range(2):
                with redirect_stdout(StringIO()) as stream:
                    phase.main([tmp, "--seal", seal])
                outputs.append(stream.getvalue())
            self.assertEqual(outputs[0], outputs[1])
            self.assertEqual(json.loads(outputs[0]), phase.evaluate(synthetic()))
            with self.assertRaisesRegex(ValueError, "manifest"):
                phase.report(folder, "bad")
            archive.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "archive"):
                phase.report(folder, seal)
