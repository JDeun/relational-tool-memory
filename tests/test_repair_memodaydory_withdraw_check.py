"""Small, deliberately inexact FP32 additions and synthetic prior checks."""

import json
import unittest

import numpy as np
from rtm_repair_memodaydory_withdraw_check import DIRECT, _prerequisites, audit


def _example(signed_zero=False):
    before = np.array(
        [[0, -0.0 if signed_zero else 0.0], [1, 0], [0.5, 0], [0.25, 0]], np.float32
    )
    delta = np.array([[0, 0], [0.25, 0], [1e8, 0], [0, 0]], np.float32)
    amplitude = delta[:, 0].copy()
    post = before.copy()
    post[1, 0] = 1.25
    post[2, 0] = 1e8
    extra = int(signed_zero)
    # Only the larger addition loses a nonzero bit pattern. An unconditional
    # add also destroys the inactive negative zero in the first row.
    legacy = {
        "rows": 4,
        "width": 2,
        "pairs": 2,
        "components": 8,
        "fullBytes": 32,
        "activeRows": 2,
        "activePairs": 2,
        "activeComponents": 2,
        "writtenRows": 2 + extra,
        "writtenPairs": 2,
        "writtenComponents": 2 + extra,
        "changedRows": 2,
        "changedPairs": 1 + extra,
        "changedComponents": 1 + extra,
        "appliedWithdrawalErrors": 1,
        "signedZeroChanges": extra,
        "maxAbsDrift": 0.5,
        "naiveExact": False,
        "bitmapBytes": 1,
        "originalBytes": 4 + 4 * extra,
        "correctionBytes": 5 + 4 * extra,
        "correctedExact": True,
        "reappliedExact": True,
        "reversedExact": True,
    }
    return before, delta, post, amplitude, legacy


class WithdrawalTest(unittest.TestCase):
    def test_row_definition_and_repair(self):
        args = _example()
        original = [v.tobytes() for v in args[:4]]
        result = audit(*args)
        self.assertEqual(result["appliedWrittenRows"], 2)
        self.assertEqual(result["frozenChangedRows"], 2)
        self.assertEqual(result["naiveWithdrawalResidualRows"], 1)
        self.assertEqual(result["naiveWithdrawalResidualPairs"], 1)
        self.assertEqual(result["naiveWithdrawalResidualComponents"], 1)
        self.assertEqual(result["correctionBytes"], 5)
        self.assertFalse(result["naiveExact"])
        for key in (
            "correctedExact",
            "reappliedExact",
            "reversedExact",
            "storedPostExact",
        ):
            self.assertTrue(result[key])
        self.assertEqual(original, [v.tobytes() for v in args[:4]])
        json.dumps(result, allow_nan=False)

    def test_inactive_signed_zero_is_not_a_write(self):
        result = audit(*_example(True))
        self.assertEqual(result["appliedWrittenRows"], 2)
        self.assertEqual(result["signedZeroChanges"], 0)
        self.assertEqual(result["naiveWithdrawalResidualRows"], 1)
        self.assertEqual(result["legacyAllRows"]["signedZeroChanges"], 1)
        self.assertEqual(result["legacyAllRows"]["naiveWithdrawalResidualRows"], 2)
        self.assertEqual(result["legacyAllRows"]["appliedWrittenRows"], 3)
        self.assertEqual(result["legacyAllRows"]["correctionBytes"], 9)

    def test_reject_changed_frozen_counts_or_storage(self):
        for key in (
            "changedRows",
            "changedComponents",
            "writtenRows",
            "originalBytes",
            "appliedWithdrawalErrors",
            "naiveExact",
            "reversedExact",
        ):
            args = _example()
            args[-1][key] = 99
            with self.assertRaises(ValueError):
                audit(*args)
        args = _example(True)
        args[2][0, 1] = 0.0
        with self.assertRaises(ValueError):
            audit(*args)

    def test_invalid_shapes_and_amplitude(self):
        for i in range(4):
            args = list(_example())
            args[i] = args[i].astype(float)
            with self.assertRaises(ValueError):
                audit(*args)
        args = _example()
        args[3][2] = 0
        with self.assertRaises(ValueError):
            audit(*args)
        args = _example()
        args[1][0, 1] = np.inf
        with self.assertRaises(ValueError):
            audit(*args)

    def test_prior_scoring_required(self):
        checks = {
            "seal": "x",
            "flow": {"verified": True, "arms": {"11": {"pendingRows": 2}}},
            "restoration": {"rows": 4},
        }
        scores = {
            "seal": "x",
            "direct": DIRECT,
            "remaining": [2] * 19,
            "hits": [3] * 19,
        }
        detail = {
            "seal": "x",
            "paired": {"hits": [3] * 19},
            "relative": {"hits": [3] * 19},
            "bands": {"overall": {"arms": {"11": {"hits": 3}}}},
        }
        _prerequisites(checks, scores, detail, "x")
        with self.assertRaises(ValueError):
            _prerequisites(checks, scores, detail, "z")
        scores["hits"][0] = 0
        with self.assertRaises(ValueError):
            _prerequisites(checks, scores, detail, "x")


if __name__ == "__main__":
    unittest.main()
