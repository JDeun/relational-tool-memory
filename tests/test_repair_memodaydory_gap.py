"""Unrelated toy slopes exercise the scalar verifier before the main grid."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import rtm_repair_memodaydory_gap as g
from rtm_repair_memodaydory_gap_check import predict, verify

try:
    import torch
except ModuleNotFoundError:
    torch = None


class Scalar(unittest.TestCase):
    def test_opposite_inputs(self):
        a, x = predict([0.5, 2.0, 1.0, 3.0, 0.0], np.float64)
        self.assertTrue(np.all(np.asarray(a)[:, :5] == 0))
        self.assertEqual(a[0][5], 0.05)
        self.assertAlmostEqual(x[0], -0.05)

    def test_wrong_array(self):
        with self.assertRaises(ValueError):
            verify(np.zeros((1, 5)), np.zeros((1, 3, 8)), np.zeros((1, 4)))

    @unittest.skipIf(torch is None, "Torch required")
    def test_cross_check(self):
        rows = g.panel()
        rows[:, 0] *= 0.75
        rows[:, 1] *= 3.0
        rows[:, 4] *= -0.5
        rows[(rows[:, 0] == 3 / 128), 0] = 1 / 32
        for name in g.META["dtypes"]:
            values, post = g.compute(rows, name)
            result = verify(rows, values, post)
            json.dumps(result, allow_nan=False)
            self.assertEqual(result["nonzeroBeforeClipping"], [0, 0, 0])
            self.assertGreater(result["nonzeroAfterClipping"], 0)
            damaged = values.copy()
            damaged[6, 2, 1] += 0.01
            with self.assertRaises(AssertionError):
                verify(rows, damaged, post)
            with self.assertRaises(ValueError):
                verify(rows, values, post[:-1])

    def test_capture_hash(self):
        with TemporaryDirectory() as f:
            path = Path(f)
            (path / "gap.json").write_text("{}")
            with self.assertRaises(ValueError):
                g.audit(path, "wrong")
