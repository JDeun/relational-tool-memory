"""Handmade two-tool checks. No experiment inputs or prediction files."""

import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_spar_grade as spar


def _toy():
    shared, independent = [0, 1, 0], [0, 0, 1]
    # A baseline shift alone does not change structure.
    calls = [
        [shared, [1, 0, 1]],
        [shared, independent],
        [independent, independent],
        [independent, shared],
    ]
    roles = [
        [active, 1 - active, active, active, 1 - active, active, lang]
        for active in (0, 1, 0, 1)
        for lang in (0, 1)
    ]
    targets = {"roles": roles, "calls": [pair for pair in calls for _ in range(2)]}
    predictions = {
        arm: {
            "change": "00110011",
            "active": "00110011"
            if arm == "selected"
            else "11111111"
            if arm == "second"
            else "00000000",
            "needs": "11001100",
            "direction": "00110011",
        }
        for arm in spar.ARMS
    }
    return targets, predictions


class Spar(unittest.TestCase):
    def test_two_tools(self):
        summary = spar._grade(*_toy(), 4)
        self.assertEqual((summary["rows"], summary["pairs"]), (8, 4))
        selected = summary["scores"]["selected"]
        self.assertEqual(selected["actual"], 8)
        self.assertEqual(selected["pairJoint"], 4)
        for group in spar.GROUPS:
            self.assertEqual(sum(cell["rows"] for cell in selected[group].values()), 8)
        first = summary["scores"]["first"]
        self.assertEqual(first["joint"], 4)
        self.assertEqual(first["fixedBySelected"], 4)
        self.assertEqual(first["lostBySelected"], 0)
        self.assertEqual(first["leaveOneToolMinGap"], 2)
        self.assertEqual(first["leaveOnePairMinGap"], 2)
        flags = spar.flags(summary)
        self.assertTrue(all(type(x) is bool and x for x in flags.values()))

    def test_announced_is_not_actual(self):
        targets, predictions = _toy()
        for role in targets["roles"][:2]:
            role[3] = 1
        predictions["selected"]["change"] = "10110011"
        result = spar._grade(targets, predictions, 4)
        selected = result["scores"]["selected"]
        self.assertEqual(selected["actual"], 7)
        self.assertEqual(selected["byLanguage"]["0"]["announced"], 4)
        self.assertEqual(selected["byLanguage"]["0"]["actual"], 3)
        self.assertEqual(selected["pairJoint"], 3)
        self.assertEqual(result["scores"]["first"]["lostBySelected"], 1)
        self.assertFalse(spar.flags(result)["passed"])

    def test_one_language_cannot_supply_the_other(self):
        targets, predictions = _toy()
        for role in targets["roles"]:
            role[4] = role[3]
        predictions["all"]["active"] = "00110001"
        result = spar.flags(spar._grade(targets, predictions, 4))
        self.assertTrue(result["strictJoint"])
        self.assertFalse(result["strictLeaveOnePair"])
        self.assertFalse(result["strictLeaveOneTool"])
        self.assertFalse(result["conflictBoth90"])
        cell = {"rows": 10, "actual": 9}
        self.assertTrue(spar._passes(cell, "actual", F(9, 10)))
        self.assertFalse(spar._passes(cell, "actual", F(9, 10), True))

    def test_baseline_thresholds_do_not_gate_selected(self):
        targets, predictions = _toy()
        predictions["embed"]["change"] = "00000000"
        result = spar.flags(spar._grade(targets, predictions, 4))
        self.assertTrue(result["strictVsembed"])
        self.assertFalse(result["languageRegimeAboveTackembed"])
        self.assertTrue(result["languageRegimeAboveTackselected"])
        self.assertTrue(result["passed"])

    def test_bad_pair_and_prediction(self):
        targets, predictions = _toy()
        with self.assertRaises(ValueError):
            spar.grade(targets, predictions)
        targets["roles"][1][-1] = 0
        with self.assertRaises(ValueError):
            spar._grade(targets, predictions, 4)
        targets, predictions = _toy()
        predictions["selected"]["change"] = "x0110011"
        with self.assertRaises(ValueError):
            spar._grade(targets, predictions, 4)
        for row in ([0, 0, 0], [0, 1, 1], [2, 0, 1]):
            with self.assertRaises(ValueError):
                spar._shared(row)
