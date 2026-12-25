"""In-memory synthetic files for the standalone Field child checker."""

import hashlib
import json
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
from rtm_repair_memodaydory_field_children import compare


def _pack(values):
    buf = BytesIO()
    np.savez(buf, **values)
    return buf.getvalue()


def _sha(payload):
    return hashlib.sha256(payload).hexdigest()


def _seal(data):
    raw = _pack(data)
    return {"pass.npz": raw, "pass.json": json.dumps({"raw": _sha(raw)}).encode()}


def _check(files):
    with patch.object(Path, "read_bytes", lambda path: files[path.name]):
        return compare("fabricated", _sha(files["pass.json"]))


class TestChildren(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        slot = np.arange(128, dtype=np.int64).reshape(2, 8, 8)
        row = slot[..., None] * 8 + np.arange(8)
        seq = np.broadcast_to(row[0, 0], row.shape).copy() + 10
        rng = np.random.default_rng(986901)
        data = {
            "order": np.array([rng.permutation(16) for _ in range(8)]),
            "lengths": seq,
            "briefLengths": seq - 1,
            "ns": slot + 1,
            "baseline": slot + 100,
            "peak": slot + 104,
            "bits": row % 3 == 0,
            "pending": row % 2 == 1,
            "relation": row[..., :4].astype(np.float64),
            "tail": row.astype(np.float32),
        }
        for i, k in enumerate(("earlier", "source", "delta", "post", "exit")):
            data[k] = np.stack([row, row + i], axis=-1).astype(np.float32)
        for i, k in enumerate(
            ("level", "trend", "message", "amplitude", "joint", "score", "final")
        ):
            data[k] = (row + i).astype(np.float64)
        cls.data = data
        cls.files = _seal(data)
        for p, b, a in np.ndindex(2, 8, 8):
            vals = {k: v[p, a, b] for k, v in data.items() if k != "order"}
            if (p, b, a) == (0, 0, 0):
                cls.warm = dict(vals, ns=55, baseline=90, peak=98)
                cls.files["warm.npz"] = _pack(cls.warm)
            cls.files[f"batch-{p}-{b}-{a}.npz"] = _pack(vals)

    def test_all_children_and_hashes(self):
        result = _check(self.files)
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["seal"], _sha(self.files["pass.json"]))
        self.assertEqual(result["raw"], _sha(self.files["pass.npz"]))
        self.assertEqual(
            (result["main"], result["warm"], result["children"]), (128, 1, 129)
        )
        self.assertEqual((result["captureFields"], result["fieldsPerChild"]), (16, 21))
        expected = {
            k: _sha(v) for k, v in self.files.items() if not k.startswith("pass.")
        }
        self.assertEqual(result["hashes"], expected)

    def test_hashes_before_load(self):
        with (
            patch.object(Path, "read_bytes", return_value=b"broken"),
            self.assertRaisesRegex(ValueError, "manifest"),
        ):
            compare("fabricated", "0" * 64)
        with self.assertRaisesRegex(ValueError, "aggregate does not match"):
            _check({**self.files, "pass.npz": b"broken"})

    def test_exact_child_alignment_and_timings(self):
        for key, wrong in (
            ("batch-1-0-1.npz", "batch-1-1-0.npz"),
            ("batch-0-0-0.npz", "warm.npz"),
        ):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                _check({**self.files, key: self.files[wrong]})

    def test_warm_payload_and_resource_validation(self):
        changed = self.warm["tail"].copy()
        changed[0] = -0.0
        self.assertEqual(changed[0], self.warm["tail"][0])
        for changes in (
            {"tail": changed},
            {"unknown": 1},
            {"ns": np.int32(55)},
            {"peak": 89},
            {"ns": np.array([55])},
            {"briefLengths": self.warm["lengths"]},
        ):
            with (
                self.subTest(keys=list(changes)),
                self.assertRaisesRegex(ValueError, "warm.npz"),
            ):
                _check({**self.files, "warm.npz": _pack({**self.warm, **changes})})

    def test_invalid_aggregate(self):
        lengths = self.data["lengths"].copy()
        lengths[1, 0, 0, 0] += 1
        for key, value in (
            ("order", self.data["order"][:, ::-1]),
            ("order", self.data["order"].astype(np.int32)),
            ("lengths", lengths),
            ("briefLengths", np.zeros_like(lengths)),
            ("tail", self.data["tail"].astype(np.float64)),
            ("post", self.data["post"][..., :1]),
            ("level", np.full_like(self.data["level"], np.inf)),
            ("baseline", self.data["peak"] + 1),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                _check(_seal({**self.data, key: value}))


if __name__ == "__main__":
    unittest.main()
