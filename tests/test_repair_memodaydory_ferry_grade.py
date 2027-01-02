"""Handwritten FERRY worlds with one equal and one opposite outcome pair."""

import json
import unittest
from unittest.mock import patch

import rtm_repair_memodaydory_ferry_grade as ferry


def toy():
    histories = [
        {"binding": b, "old": [], "requests": [], "anchor": 0} for b in ([1, 0], [1, 1])
    ]
    targets = [
        {"outcomes": [0, 1], "ambiguous": 1},
        {"outcomes": [1, 1], "ambiguous": 0},
    ]
    lanes = "110000" * 2 + "001111" * 2 + "001100" * 2 + "110011" * 2
    labels = lanes[:24] + "1" * 24
    choices, predictions, stats = {}, {}, {}
    for seed in ferry.SEEDS:
        choices[seed] = {arm: lanes for arm in ferry.CHOICE_ARMS}
        choices[seed]["fixed"] = "0" * 48
        choices[seed]["uniform"] = choices[seed]["withdrawn"] = "1" * 48
        choices[seed]["upper"] = "".join(
            str(1 - int(b)) if i % 6 >= 4 else b for i, b in enumerate(lanes)
        )
        predictions[seed] = {
            arm: {"bits": labels, "defer": "1" * 48} for arm in ferry.ARMS
        }
        scores = {arm: 0.12 for arm in ferry.ARMS}
        scores.update(
            fixed=0.13, uniform=0.125, withdrawn=0.125, direct=0.10, immediate=0.16
        )
        stats[seed] = {
            "restored": True,
            "withdrawn": True,
            "generalIdentity": True,
            "brier": scores,
            "other": 0.5,
        }
    return histories, targets, choices, predictions, stats


def flip(value, i):
    return value[:i] + str(1 - int(value[i])) + value[i + 1 :]


@patch.multiple(ferry, _TOOLS=("8", "9"), _WORLDS_PER_TOOL=1)
class TestFerry(unittest.TestCase):
    def test_reversals_and_ambiguous_upper(self):
        result = ferry.grade(*toy())
        json.dumps(result, allow_nan=False)
        self.assertTrue(result["mechanism"])
        self.assertEqual(result["rows"], 48)
        seed = result["seeds"]["992401"]
        self.assertLess(seed["vsDirect"]["brierGain"], 0)
        self.assertGreater(seed["vsImmediate"]["brierGain"], 0)
        self.assertEqual(seed["choices"]["upper"]["laneMatches"], 32)
        self.assertEqual(seed["choices"]["upper"]["explicitMatches"], 32)
        self.assertEqual(
            seed["choices"]["internal"]["bindingPairs"]["same"]["flips"], 12
        )
        s = seed["scores"]["internal"]
        self.assertEqual(s["pairedCorrect"], 24)
        self.assertEqual(s["correct"], 48)
        self.assertEqual(s["bindingPairs"]["opposite"]["flips"], 12)
        self.assertEqual(s["bindingPairs"]["same"]["flips"], 0)
        self.assertEqual(s["byRole"]["ambiguous"]["correct"], 16)

    def test_tool_role_and_language(self):
        args = toy()
        pred = args[3]["992402"]["direct"]
        pred["bits"] = flip(pred["bits"], 5)
        seed = ferry.grade(*args)["seeds"]["992402"]
        score = seed["scores"]["direct"]
        self.assertEqual(score["byRole"]["ambiguous"]["correct"], 15)
        self.assertEqual(score["byLanguage"]["ko"]["fixedByInternal"], 1)
        self.assertEqual(score["leaveOneToolOut"]["9"]["correct"], 23)
        self.assertEqual(score["byTool"]["9"]["correct"], 24)
        self.assertEqual(score["nuisanceBitChanges"], 1)
        self.assertEqual(score["bindingPairs"]["opposite"]["flips"], 11)

    def test_each_nuisance_and_both_seeds(self):
        for field, key in (
            ("bits", "nuisanceBits"),
            ("defer", "nuisanceDefer"),
            ("action", "nuisanceActions"),
        ):
            args = toy()
            for arm in ("internal", "restored"):
                if field == "action":
                    choice = args[2]["992402"]
                    choice[arm] = flip(choice[arm], 18)
                else:
                    pred = args[3]["992402"][arm]
                    pred[field] = flip(pred[field], 18)
            result = ferry.grade(*args)
            self.assertFalse(result["mechanism"])
            self.assertTrue(result["seeds"]["992401"]["mechanism"])
            self.assertFalse(result["seeds"]["992402"]["criteria"][key])

    def test_ambiguous_excluded_from_threshold(self):
        args = toy()
        actions = args[2]["992402"]
        actions["internal"] = actions["restored"] = actions["upper"]
        self.assertTrue(ferry.grade(*args)["mechanism"])
        actions["internal"] = actions["restored"] = actions["fixed"]
        self.assertFalse(ferry.grade(*args)["seeds"]["992402"]["criteria"]["explicit"])

    def test_private_flags_and_public_replay(self):
        for arm in ("restored", "withdrawn", "generalIdentity"):
            args = toy()
            args[4]["992401"][arm] = False
            self.assertFalse(ferry.grade(*args)["mechanism"])
        for arm in ("restored", "withdrawn"):
            args = toy()
            actions = args[2]["992401"]
            actions[arm] = flip(actions[arm], 0)
            self.assertFalse(ferry.grade(*args)["mechanism"])
            args = toy()
            args[4]["992401"]["brier"][arm] = 0.124
            self.assertFalse(ferry.grade(*args)["mechanism"])
        args = toy()
        args[4]["992402"]["brier"]["fixed"] = 0.1249999
        self.assertFalse(ferry.grade(*args)["mechanism"])

    def test_reject_inconsistent_public_inputs(self):
        for arm in ("fixed", "upper"):
            args = toy()
            choices = args[2]["992401"]
            choices[arm] = flip(choices[arm], 0)
            with self.assertRaises(ValueError):
                ferry.grade(*args)
        for score in (True, float("nan"), 0.01):
            args = toy()
            args[4]["992401"]["brier"]["before"] = score
            with self.assertRaises(ValueError):
                ferry.grade(*args)
        args = toy()
        args[1][0]["ambiguous"] = True
        with self.assertRaises(ValueError):
            ferry.grade(*args)
        args = toy()
        args[0][0]["binding"] = [0]
        with self.assertRaises(ValueError):
            ferry.grade(*args)
