"""Two toy worlds with matched and opposite lane labels."""

import json
import unittest
from unittest.mock import patch

import rtm_repair_memodaydory_scope_grade as scope


def toy():
    choices, predictions, stats = {}, {}, {}
    for seed in scope.SEEDS:
        choices[seed] = {arm: "0011" * 6 for arm in scope.CHOICE_ARMS}
        choices[seed]["fixed"] = "0" * 24
        predictions[seed] = {
            arm: {"bits": "1100" * 3 + "1111" * 3, "defer": "1" * 24}
            for arm in scope.ARMS
        }
        scores = {arm: 0.12 for arm in scope.ARMS}
        scores.update(
            uniform=0.125, fixed=0.13, direct=0.10, before=0.15, withdrawn=0.15
        )
        stats[seed] = {
            "brier": scores,
            "restored": True,
            "withdrawn": True,
            "generalIdentity": True,
            "extra": 0.001,
        }
    return [[1, 0], [1, 1]], choices, predictions, stats


@patch.multiple(scope, _TOOLS=("8", "9"), _NOTES=((0, 1),))
class TestScope(unittest.TestCase):
    def test_mechanism_independent_of_direct(self):
        result = scope.grade(*toy())
        json.dumps(result, allow_nan=False)
        self.assertTrue(result["mechanism"])
        seed = result["seeds"]["992301"]
        self.assertLess(seed["vsDirect"]["brierGain"], 0)
        self.assertEqual(seed["stats"]["extra"], 0.001)
        self.assertEqual(seed["choices"]["internal"]["laneMatches"], 24)
        self.assertEqual(seed["choices"]["fixed"]["agreeInternal"], 12)
        scores = seed["scores"]["internal"]
        self.assertEqual(scores["pairedCorrect"], 12)
        self.assertEqual(scores["lanePairs"]["oppositeBothCorrect"], 6)
        self.assertEqual(scores["lanePairs"]["sameFlips"], 0)
        self.assertEqual(scores["byLane"]["remote"]["correct"], 12)

    def test_matched_contrasts_and_wording_groups(self):
        args = toy()
        record = args[2]["992301"]["direct"]
        bits = list(record["bits"])
        bits[5] = "0"  # world 0, paraphrase, local, ko
        bits[22] = "0"  # world 1, distractor, remote, en
        record["bits"] = "".join(bits)
        scored = scope.grade(*args)["seeds"]["992301"]["scores"]["direct"]
        pairs = scored["lanePairs"]
        self.assertEqual(pairs["oppositeFlips"], 5)
        self.assertEqual(pairs["sameFlips"], 1)
        self.assertEqual(pairs["byVariantLanguage"]["distractor"]["en"]["sameFlips"], 1)
        self.assertEqual(
            pairs["byVariantLanguage"]["paraphrase"]["ko"]["oppositeFlips"], 0
        )
        self.assertEqual(
            scored["variantDisagreements"], {"paraphrase": 1, "distractor": 1}
        )
        self.assertEqual(scored["byVariant"]["plain"]["correct"], 8)
        self.assertEqual(scored["byLanguage"]["en"]["correct"], 11)
        self.assertEqual(scored["byTool"]["8"]["correct"], 11)
        self.assertEqual(scored["leaveOneToolOut"]["9"]["correct"], 11)
        self.assertEqual(scored["fixedByInternal"], 2)

    def test_choice_threshold_and_both_seeds(self):
        args = toy()
        for count in (15, 16):
            args[1]["992302"]["internal"] = ("0011" * 6)[:count] + ("1100" * 6)[count:]
            result = scope.grade(*args)
            self.assertEqual(result["mechanism"], count == 16)
            self.assertTrue(result["seeds"]["992301"]["mechanism"])
            self.assertEqual(
                result["seeds"]["992302"]["criteria"]["laneMatches"], count == 16
            )

    def test_criteria(self):
        for flag in ("withdrawn", "restored", "generalIdentity"):
            args = toy()
            args[3]["992301"][flag] = False
            self.assertFalse(scope.grade(*args)["mechanism"])
        for arm in ("withdrawn", "restored"):
            args = toy()
            args[2]["992301"][arm]["defer"] = "0" + "1" * 23
            self.assertFalse(scope.grade(*args)["mechanism"])
            args = toy()
            args[3]["992301"]["brier"][arm] = 0.117
            self.assertFalse(scope.grade(*args)["mechanism"])
        for arm in ("fixed", "uniform"):
            args = toy()
            args[3]["992301"]["brier"][arm] = 0.12499
            self.assertFalse(scope.grade(*args)["mechanism"])

    def test_accuracy_independent_of_brier(self):
        args = toy()
        for arm in ("internal", "restored"):
            record = args[2]["992302"][arm]
            record["bits"] = "0" + record["bits"][1:]
        result = scope.grade(*args)
        self.assertFalse(result["mechanism"])
        checks = result["seeds"]["992302"]["criteria"]
        self.assertTrue(checks["fixedBrier"])
        self.assertFalse(checks["fixedAccuracy"])

    def test_bad_inputs(self):
        for arm in ("upper", "fixed"):
            args = toy()
            args[1]["992302"][arm] = "1" * 24
            with self.assertRaises(ValueError):
                scope.grade(*args)
        for brier in (0.001, float("nan"), True):
            args = toy()
            args[3]["992301"]["brier"]["before"] = brier
            with self.assertRaises(ValueError):
                scope.grade(*args)
        args = toy()
        args[0][0][1] = False
        with self.assertRaises(ValueError):
            scope.grade(*args)
        args = toy()
        args[2]["992301"]["direct"]["bits"] = "0" * 23
        with self.assertRaises(ValueError):
            scope.grade(*args)
