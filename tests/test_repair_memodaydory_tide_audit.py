"""A single four-variable toy. No panel, model or private state required."""

import json
import unittest
from unittest.mock import patch

import rtm_repair_memodaydory_tide_audit as audit


def pair(u, d):
    return [[u, 0, 0], [u, 1, d]]


def toy():
    row = {
        "n": 4,
        "x": 3,
        "anchor": [3, 0, 1],
        "old": [pair(0, 0), pair(1, 1), pair(2, 1), pair(4, 0), pair(8, 0)],
        "initial": pair(2, 1),
        "options": [0, 1, 4],
    }
    choices = {
        s: {name: ("02" if name == "internal" else "00") for name in audit.POLICIES}
        for s in audit.SEEDS
    }
    preds = {
        s: {
            "mixture": {"bits": "11", "defer": "00"},
            "flat": {"bits": "00", "defer": "11"},
            "oracleAtInternal": {"bits": "11", "defer": "00"},
        }
        for s in audit.SEEDS
    }
    return [row], [{"0": pair(0, 0), "2": pair(4, 0)}], choices, preds, [1]


@patch.object(audit, "_N", 1)
class TestAudit(unittest.TestCase):
    def test_exact_tie_and_threshold(self):
        result = audit.audit(*toy())
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["prior"]["brier"], 0.04)
        self.assertEqual(result["prior"]["correct"], 1)
        for seed in audit.SEEDS:
            mix = result["seeds"][seed]["mixture"]
            self.assertEqual(mix["priorRisk"], 0.16)
            self.assertEqual(mix["selectedRisk"], 0.1375)
            self.assertEqual(mix["posteriorRisk"], 7 / 64)
            self.assertEqual(mix["brier"], 1 / 64)
            self.assertEqual(mix["uncertain"], 2)
            # The two language variants purchase distinct checks. Each
            # posterior must use just its own check, never their joint result.
            inner = result["seeds"][seed]["internal"]
            self.assertAlmostEqual(inner["brier"], (1 / 64 + 4 / 169) / 2)
            self.assertEqual(inner["correct"], 2)
            self.assertEqual(result["seeds"][seed]["flat"], mix)

    def test_illegal_extra_or_missing_response(self):
        for key in ("0", "1", "2"):
            args = toy()
            if key == "1":
                args[1][0][key] = pair(1, 1)
            else:
                del args[1][0][key]
            with self.assertRaises(ValueError):
                audit.audit(*args)

    def test_tie_break(self):
        for arm in ("mixture", "flat"):
            args = toy()
            args[2][audit.SEEDS[1]][arm] = "10"
            args[1][0]["1"] = pair(1, 1)
            with self.assertRaisesRegex(ValueError, "action"):
                audit.audit(*args)

    def test_public_mismatch(self):
        for arm in ("mixture", "flat", "oracleAtInternal"):
            for field in ("bits", "defer"):
                args = toy()
                args[3][audit.SEEDS[0]][arm][field] = "01"
                with self.assertRaisesRegex(ValueError, "prediction"):
                    audit.audit(*args)

    def test_joint_impossibility(self):
        args = toy()
        # Observing zero fixes polarity, input 1 fixes the first bit and
        # the initial check fixes the second. This forces the target to 1.
        args[1][0]["1"] = pair(1, 1)
        args[2][audit.SEEDS[1]]["fixed"] = "11"
        args[4][0] = 0
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            audit.audit(*args)

    def test_malformed(self):
        for value in (None, [[0, 0, 0]], pair(0, True), pair(4, 0)):
            args = toy()
            args[1][0]["0"] = value
            with self.assertRaises(ValueError):
                audit.audit(*args)
        args = toy()
        args[2][audit.SEEDS[0]]["fixed"] = "03"
        with self.assertRaises(ValueError):
            audit.audit(*args)
