"""Verify a small fabricated archive without accessing study folders."""

import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from rtm_repair_memodaydory_slope_children import FIELDS, TIMING, compare, require


class Children(unittest.TestCase):
    def test_only_stored_fields(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            src = {k: np.arange(88).reshape(11, 8, 1) for k in FIELDS}
            times = {k: np.arange(264).reshape(3, 11, 8) for k in TIMING}
            np.savez(folder / "devrun.npz", **src, **times)
            sha = hashlib.sha256((folder / "devrun.npz").read_bytes()).hexdigest()
            manifest = folder / "devrun.json"
            manifest.write_text(json.dumps({"raw": sha}))
            seal = hashlib.sha256(manifest.read_bytes()).hexdigest()
            np.savez(folder / "warm.npz", **{k: x[0, 0] for k, x in src.items()})
            for r, b, j in np.ndindex(3, 8, 11):
                fields = {k: x[r, j, b] for k, x in times.items()}
                if not r:
                    fields.update({k: x[j, b] for k, x in src.items()})
                np.savez(folder / f"batch-{r}-{b}-{j}.npz", **fields)
            self.assertEqual(compare(folder, seal)["resourceRecords"], 264)
            with self.assertRaises(ValueError):
                compare(folder, "0" * 64)
            np.savez(folder / "batch-1-0-0.npz", ns=3, peak=3, baseline=3)
            with self.assertRaisesRegex(ValueError, "mismatch"):
                compare(folder, seal)

    def test_signed_zero(self):
        with self.assertRaises(ValueError):
            require(np.zeros(2), -np.zeros(2), "test")
