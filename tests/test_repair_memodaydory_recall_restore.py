"""Offline FP32 cancellation, signed-zero and packed restoration checks."""

import json
import unittest

import numpy as np
from rtm_repair_memodaydory_recall_restore import _apply, restore


class RestoreRead(unittest.TestCase):
    def audit(self, h, delta):
        before = h.copy(), delta.copy()
        report = restore(h, delta)
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)
        for key in ("correctedExact", "reappliedExact", "reversedExact", "normsExact"):
            self.assertIs(report[key], True)
        for source, snapshot in zip((h, delta), before, strict=True):
            np.testing.assert_array_equal(
                source.view(np.uint32), snapshot.view(np.uint32)
            )
        return report

    def test_mixed_scales_and_payload(self):
        h = np.zeros((4, 3), dtype=np.float32)
        delta = np.zeros_like(h)
        h[0] = [1, -0.0, 0]
        h[2, 2] = np.finfo(np.float32).smallest_subnormal
        h[3, 0] = -1
        delta[0, 0] = 2**28
        delta[2, 2] = 1
        delta[3, 0] = -(2**28)
        result = self.audit(h, delta)
        expected = {
            "rows": 4,
            "pairs": 2,
            "width": 3,
            "components": 12,
            "activeComponents": 3,
            "activeRows": 3,
            "activePairs": 2,
            "writtenComponents": 4,
            "changedComponents": 4,
            "changedRows": 3,
            "changedPairs": 2,
            "signedZeroChanges": 1,
            "maxAbsDrift": 1.0,
            "maxAbsNormDrift": 1.0,
            "fullBytes": 48,
            "bitmapBytes": 2,
            "originalBytes": 16,
            "correctionBytes": 18,
            "naiveExact": False,
        }
        for key, value in expected.items():
            self.assertEqual(result[key], value, key)
        # Row-major positions 0, 1, 8, 9, little-endian within each byte.
        bitmap = np.array([3, 3], dtype=np.uint8)
        payload = np.array([0x3F800000, 0x80000000, 1, 0xBF800000], dtype=np.uint32)
        repaired = _apply((h + delta) - delta, bitmap, payload)
        np.testing.assert_array_equal(repaired.view(np.uint32), h.view(np.uint32))

    def test_signed_zero_is_a_bit_error_with_zero_numeric_drift(self):
        h = np.array([[-0.0], [0.0]], dtype=np.float32)
        delta = np.zeros_like(h)
        result = self.audit(h, delta)
        self.assertFalse(result["naiveExact"])
        self.assertEqual(result["activeRows"], 0)
        self.assertEqual(result["changedComponents"], 1)
        self.assertEqual(result["signedZeroChanges"], 1)
        self.assertEqual(result["correctionBytes"], 5)
        self.assertEqual(result["maxAbsDrift"], 0.0)
        self.assertEqual(result["driftL2"]["max"], 0.0)

    def test_exact_withdrawal_and_row_norms(self):
        h = np.array([[3, 4], [0, 0]], dtype=np.float32)
        delta = np.array([[-3, -4], [6, 8]], dtype=np.float32)
        result = self.audit(h, delta)
        self.assertTrue(result["naiveExact"])
        self.assertEqual(result["beforeL2"], {"min": 0, "median": 2.5, "max": 5})
        self.assertEqual(result["afterL2"], {"min": 0, "median": 5, "max": 10})
        self.assertEqual(result["writeL2"], {"min": 5, "median": 7.5, "max": 10})
        self.assertEqual(result["withdrawL2"], result["beforeL2"])
        self.assertEqual(result["correctionBytes"], 1)
        self.assertEqual(result["changedPairs"], 0)
        self.assertEqual(result["writtenPairs"], 1)

    def test_strided_pairs_and_extremes(self):
        rng = np.random.default_rng(839)
        h = rng.normal(size=(12, 9)).astype(np.float32)[:, ::-1]
        delta = rng.normal(size=(12, 18)).astype(np.float32)[:, ::2]
        h[0, 1] = np.finfo(np.float32).max
        h[3, 3] = np.finfo(np.float32).smallest_subnormal
        error = ((h + delta) - delta).view(np.uint32) != h.view(np.uint32)
        result = self.audit(h, delta)
        self.assertEqual(result["changedComponents"], int(error.sum()))
        self.assertEqual(result["changedRows"], int(error.any(axis=1).sum()))
        self.assertEqual(result["changedPairs"], int(error.reshape(6, -1).any(1).sum()))
        self.assertEqual(result["correctionBytes"], (h.size + 7) // 8 + 4 * error.sum())

    def test_malformed_inputs_and_overflow(self):
        x = np.ones((4, 3), dtype=np.float32)
        for bad in (
            x.tolist(),
            x.astype(np.float64),
            x.astype(int),
            x[:0],
            x[:, :0],
            x[:3],
            x[:, 0],
            x[None],
            x * np.inf,
            x * -np.inf,
            x * np.nan,
            np.ma.masked_array(x),
        ):
            with self.assertRaises(ValueError):
                restore(bad, bad)
        for bad in (x[:2], x[:, :1], x * np.nan):
            with self.assertRaises(ValueError):
                restore(x, bad)
        huge = np.full_like(x, np.finfo(np.float32).max)
        with self.assertRaises(ValueError):
            restore(huge, huge)
