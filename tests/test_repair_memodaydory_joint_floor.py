"""Mask algebra and row-layer checks on fabricated masks alone."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from rtm_repair_memodaydory_joint_floor import compare, report


def case(a, j):
    amp = np.zeros((8, 8, 8))
    amp.reshape(8, 64)[:, :a] = -1
    pending = np.zeros_like(amp, dtype=bool)
    pending.reshape(8, 64)[:, a : a + j] = True
    pending[1, 0, 0] = True
    oracle = {
        "parityPassed": True,
        "menus": {
            "optimistic": {"minimumPending": j, "possibleWithFewerPending": False}
        },
    }
    return amp, pending, oracle


class JointFloorTests(unittest.TestCase):
    def test_every_eight_row_mask(self):
        # 256 active sets x 256 base sets x 256 candidate patterns on active.
        masks = np.arange(256, dtype=np.uint8)
        for active in masks:
            fixed = masks[:, None] & ~active
            chosen = fixed | (active & masks[None, :])
            self.assertFalse((fixed & ~chosen).any())
            np.testing.assert_array_equal(
                chosen == fixed, np.broadcast_to((masks & active) == 0, chosen.shape)
            )

    def test_strict_boundary_using_explicit_layer_counts(self):
        for plan in ((28, 31, 33), (25, 28, 30)):
            _, s, e = plan
            for a in range(65):
                j = 64 - a
                result = compare(plan, *case(a, j))["bound"]
                early = sum((64 - a if layer <= e else j) for layer in range(s + 1, 52))
                self.assertEqual(early, result["hypotheticalEarlyJointRowLayers"])
                possible = [
                    j - rem
                    for rem in range(j + 1)
                    if sum((64 if layer <= e else rem) for layer in range(s + 1, 52))
                    < early
                ]
                self.assertEqual(
                    bool(possible), result["enoughJointPendingEvenIfAllRemoved"]
                )
                if possible:
                    self.assertEqual(
                        min(possible),
                        result["requiredPendingReductionAtZeroEarlyExits"],
                    )
                self.assertTrue(result["actualWriteContainsJoint"])
                json.dumps(result, allow_nan=False)

    def test_fails_closed_on_changed_support_or_pending(self):
        for reason in range(3):
            amp, pending, oracle = case(23, 7)
            if reason == 0:
                amp[7, 1, 0] = 0
            elif reason == 1:
                pending[7, 0, 0] = True
            else:
                oracle["parityPassed"] = False
            self.assertIsNone(compare((28, 31, 33), amp, pending, oracle)["bound"])

    def test_oracle_freeze_and_actual_write_are_separate(self):
        amp, pending, oracle = case(20, 12)
        pending[1, 3, 0] = False
        result = compare((25, 28, 30), amp, pending, oracle)
        self.assertEqual(result["inactivePendingChanges"]["write"], 1)
        self.assertFalse(result["bound"]["actualWriteContainsJoint"])
        oracle["menus"]["optimistic"]["minimumPending"] = 11
        with self.assertRaises(ValueError):
            compare((25, 28, 30), amp, pending, oracle)

    def test_requires_prior_action_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                report(Path(tmp), "seal")
            (Path(tmp) / "oracle.json").write_text('{"seal":"changed"}')
            with self.assertRaisesRegex(ValueError, "sealed action"):
                report(Path(tmp), "seal")


if __name__ == "__main__":
    unittest.main()
