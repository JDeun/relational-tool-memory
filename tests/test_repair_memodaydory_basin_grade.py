"""Synthetic four-episode BASIN checks. No experiment files or panel."""

import json
import unittest
from unittest.mock import patch

import rtm_repair_memodaydory_basin_grade as basin


def toy():
    choices, predictions, stats = {}, {}, {}
    for seed in basin.SEEDS:
        choices[seed] = {arm: "01201201" for arm in basin.CHOICE_ARMS}
        choices[seed]["fixed"] = "1" * 8
        predictions[seed] = {
            arm: {"bits": "00110011", "defer": "1" * 8} for arm in basin.ARMS
        }
        brier = {arm: 0.1 for arm in basin.ARMS}
        brier.update(
            uniform=0.105,
            fixed=0.12,
            before=0.096,
            withdrawn=0.096,
            hierarchy=0.077,
            hierarchyAtInternal=0.095,
        )
        stats[seed] = {
            "brier": brier,
            "restored": True,
            "withdrawn": True,
            "extra": 0.01,
        }
    return [0, 1, 0, 1], choices, predictions, stats


def groups():
    return {
        "byMode": {
            name: [2 * i, 2 * i + 1]
            for i, name in enumerate(("keep", "invert", "fresh", "swap"))
        },
        "byTool": {"6": [0, 1, 2, 3], "7": [4, 5, 6, 7]},
        "byN": {"5": [0, 1, 2, 3], "7": [4, 5, 6, 7]},
        "byLanguage": {"en": [0, 2, 4, 6], "ko": [1, 3, 5, 7]},
        "leaveOneToolOut": {"6": [4, 5, 6, 7], "7": [0, 1, 2, 3]},
    }


@patch.multiple(basin.tide, _WORLDS=4, _ROWS=8, _groups=groups)
class TestBasin(unittest.TestCase):
    def test_inclusive_gain_and_hierarchy_decomposition(self):
        result = basin.grade(*toy())
        json.dumps(result, allow_nan=False)
        self.assertTrue(result["activeImprovement"])
        report = result["seeds"]["992201"]
        self.assertAlmostEqual(report["selectionBrierGap"], 0.018)
        self.assertAlmostEqual(report["readoutBrierGap"], 0.005)
        self.assertEqual(report["choices"]["fixed"]["counts"], [0, 8, 0])
        self.assertEqual(report["choices"]["zero"]["counts"], [3, 3, 2])
        self.assertEqual(report["scores"]["internal"]["pairedCorrect"], 4)
        self.assertEqual(report["stats"]["extra"], 0.01)

    def test_force_loss_and_dominant_groups(self):
        args = toy()
        pred = args[2]["992201"]
        for arm in ("internal", "restored"):
            pred[arm]["bits"] = "00100011"
        result = basin.grade(*args)
        self.assertFalse(result["activeImprovement"])
        first = result["seeds"]["992201"]
        self.assertFalse(first["criteria"]["fixedAccuracy"])
        self.assertTrue(first["criteria"]["fixedBrier"])
        self.assertTrue(result["seeds"]["992202"]["activeImprovement"])
        uniform = first["scores"]["uniform"]
        self.assertEqual(uniform["byMode"]["invert"]["lostByInternal"], 1)
        self.assertEqual(uniform["byLanguage"]["ko"]["lostByInternal"], 1)
        self.assertEqual(uniform["leaveOneToolOut"]["6"]["lostByInternal"], 0)

    def test_either_comparator_can_block_improvement(self):
        for arm in ("uniform", "fixed"):
            args = toy()
            args[3]["992202"]["brier"][arm] = 0.10499999
            result = basin.grade(*args)
            self.assertFalse(result["activeImprovement"])
            self.assertFalse(result["seeds"]["992202"]["criteria"][arm + "Brier"])

    def test_public_and_private_restoration(self):
        for arm in ("withdrawn", "restored"):
            args = toy()
            args[3]["992201"][arm] = False
            self.assertFalse(basin.grade(*args)["activeImprovement"])
            args = toy()
            args[2]["992201"][arm]["defer"] = "01111111"
            self.assertFalse(basin.grade(*args)["activeImprovement"])
            args = toy()
            args[3]["992201"]["brier"][arm] = 0.112
            self.assertFalse(basin.grade(*args)["activeImprovement"])

    def test_inconsistent_scores_or_streams(self):
        for score in (float("nan"), True, 0.001, 0.9):
            args = toy()
            args[3]["992201"]["brier"]["direct"] = score
            with self.assertRaises(ValueError):
                basin.grade(*args)
        args = toy()
        args[1]["992201"]["fixed"] = "1" * 7 + "0"
        with self.assertRaises(ValueError):
            basin.grade(*args)
        args = toy()
        args[2]["992201"]["edited"]["bits"] = "1" * 7
        with self.assertRaises(ValueError):
            basin.grade(*args)
        args = toy()
        args[0][0] = True
        with self.assertRaises(ValueError):
            basin.grade(*args)
