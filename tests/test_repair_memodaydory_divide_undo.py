"""Toy half-ULP writes with a disabled pair and signed zeros."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from rtm_repair_memodaydory_divide_undo import audit, measure


def example():
    active = np.array([True, False])
    x = np.ones((2, 2, 8), np.float32)
    x[1, 0, 0] = -0.0
    plan = np.zeros_like(x)
    plan[0, 0, 0] = 2**-24
    plan[:, 1] = -plan[:, 0]
    post = np.where(active[:, None, None], x + plan, x)
    return x, plan, post, post - x, active


class UndoTrial(unittest.TestCase):
    def test_active_pairs_only(self):
        got = measure(*example())
        for k in (
            "pairs",
            "untouched",
            "lost",
            "lostPairs",
            "vanished",
            "driftCoordinates",
        ):
            self.assertEqual(got[k], 1)
        self.assertTrue(got["restored"])
        self.assertEqual(got["snapshotBytes"], 64)
        self.assertEqual(got["correctionBytes"], 6)
        self.assertEqual(got["stepAndCorrectionBytes"], 38)

    def test_inactive_zero_sign_and_corruption(self):
        for field, idx in ((1, (0, 1, 1)), (2, (1, 0, 0)), (3, (0, 0, 2))):
            args = example()
            args[field].view(np.uint32)[idx] ^= 1 << 31
            with self.assertRaises(ValueError):
                measure(*args)
        x, plan, post, _, active = example()
        post[0, 0, 1] = 2
        with self.assertRaises(ValueError):
            measure(x, plan, post, post - x, active)

    def test_missing_primary(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(FileNotFoundError):
            audit(Path(tmp), "unsealed")

    def test_synthetic_runner_trace(self):
        from test_repair_memodaydory_divide_check import fixture

        raw, _, _ = fixture()
        for i in range(3):
            args = [
                a.reshape(32, 2, 3072)
                for a in (
                    raw["xend"],
                    raw["planned"][i],
                    raw["post"][i],
                    raw["early"][5 + i],
                )
            ]
            result = measure(*args, raw["signal"].reshape(32))
            self.assertEqual(result["pairs"], 24)
            self.assertEqual(result["untouched"], 8)
            self.assertTrue(result["restored"])
