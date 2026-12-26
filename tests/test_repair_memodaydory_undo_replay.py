"""Exact restoration and offset accounting on fabricated FP32 endpoints."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from rtm_repair_memodaydory_undo_replay import cycle, regenerate, report, summarize

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    from rtm_repair_memodaydory_field_forward import _proposal
    from rtm_repair_memodaydory_undo_replay import check


class UndoCheckTests(unittest.TestCase):
    def test_arithmetic_and_payloads(self):
        rng = np.random.default_rng(815300)
        h = rng.normal(size=(8, 33)).astype(np.float32)
        d = (0.06 * rng.normal(size=h.shape)).astype(np.float32)
        h[0, 0] = -0.0
        d[0, 0] = 0.0
        h[0, 1] = 1e-15
        d[0, 1] = 1
        post = np.where(d != 0, h + d, h)
        repaired, row = cycle(h, post, d)
        self.assertEqual(repaired.tobytes(), h.tobytes())
        self.assertGreater(row["escapeWords"], 0)
        self.assertGreater(row["neighborWords"], 0)
        self.assertTrue(row["secondUndoExact"])
        self.assertEqual(
            row["packedBytes"],
            33 + (row["residualWords"] + 3) // 4 + 4 * row["escapeWords"],
        )
        stable = {**row, "signalsExact": True, "regeneratedExact": True}
        records = [stable] * 8
        exact = summarize(records, 8 * d.nbytes, 512, 8 * d.nbytes)
        self.assertEqual(exact["withExistingDirections"], 8 * row["packedBytes"] + 512)
        records[4] = {**stable, "regeneratedExact": False}
        fallback = summarize(records, 8 * d.nbytes, 512, 8 * d.nbytes)
        self.assertIsNone(fallback["withExistingDirections"])
        self.assertTrue(fallback["exact"])

    def test_zero_direction_and_signed_zero(self):
        a = np.array([0.0, -0.0, 0.75, -0.125, 1.0, -1.0, 1e-4, 0.0])
        w = np.tile(np.array([3.0, -4.0, -0.0]), (4, 1))
        ref = (a[:, None] * (w / 5).repeat(2, axis=0)).astype(np.float32)
        for reverse in (False, True):
            actual = regenerate(a, w, reverse)
            self.assertEqual(actual.tobytes(), (-ref if reverse else ref).tobytes())
        with self.assertRaises(ValueError):
            regenerate(a, w * 0, False)

    @unittest.skipIf(torch is None, "requires torch")
    def test_from_frozen_proposals(self):
        rng = np.random.default_rng(815301)
        p = {
            k: rng.normal(size=(8, 4, n))
            for k, n in (("level", 8), ("relation", 16), ("trend", 8))
        }
        p["scales"] = rng.random((8, 4, 3))
        z = {
            k: rng.normal(size=(8, 8, 8)).astype(np.float32)
            for k in ("source", "earlier")
        }
        rows = [
            _proposal(z["earlier"][b], z["source"][b], {k: x[b] for k, x in p.items()})
            for b in range(8)
        ]
        z["amplitude"] = np.stack([x["amplitude"] for x, _ in rows])
        proposal = np.stack([u for _, u in rows])
        for arm in ("write", "reverse", "reapply"):
            d = (-proposal if arm == "reverse" else proposal).astype(np.float32)
            z["delta"] = d
            z["post"] = np.where(d != 0, z["source"] + d, z["source"])
            result = check(z, p, arm)
            json.dumps(result, allow_nan=False)
            self.assertTrue(result["exact"])
            self.assertTrue(result["regeneratedExact"])
            self.assertEqual(result["expandedLevelBytes"], result["deltaBytes"])

    def test_previous_steps_required(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(FileNotFoundError):
                report(Path(folder), "seal")
            (Path(folder) / "joint_floor.json").write_text('{"seal":"different"}')
            with self.assertRaisesRegex(ValueError, "receipt"):
                report(Path(folder), "seal")


if __name__ == "__main__":
    unittest.main()
