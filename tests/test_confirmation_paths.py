import tempfile
import unittest
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_paths as p


class TestPaths(unittest.TestCase):
    def test_digest(self):
        a = np.arange(12)
        self.assertNotEqual(p.digest({"x": a}), p.digest({"x": a.reshape(3, 4)}))
        self.assertNotEqual(p.digest({"x": a}), p.digest({"x": a.view(float)}))
        with self.assertRaises(ValueError):
            p.digest({"x": np.array([np.nan])})

    def test_source(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            data = {"x": np.arange(6)}
            manifest = {"a.npz": p.digest(data)}
            np.savez(root / "a.npz", **data)
            np.testing.assert_array_equal(
                p.read(root, manifest, "a.npz")["x"], data["x"]
            )
            np.savez(root / "a.npz", x=np.arange(7))
            with self.assertRaises(ValueError):
                p.read(root, manifest, "a.npz")
