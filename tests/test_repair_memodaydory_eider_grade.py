import unittest
from unittest.mock import patch

import rtm_repair_memodaydory_eider_grade as g
from rtm_repair_memodaydory_pochard_grade import Case


def hand_cases():
    # Exactly two physical events, one per grammar.
    return [
        Case(
            2 * j + ko,
            m,
            (tool, 1, 0, 0, ko, 0, 1, 0),
            0,
            1 - m,
            (1, 1 - m, m),
            (0, 1, 1, 0),
            "weakNegative" if m else "weakPositive",
        )
        for j, tool in enumerate((0, 4))
        for ko in range(2)
        for m in range(2)
    ]


def table(action):
    return {
        "base": [[0, 0] for _ in range(16)],
        "early": [[[0, 0], [0, 0]] for _ in range(16)],
        "action": [[[action, action], [action, action]] for _ in range(16)],
        **{
            k: [[[[0, 0], [0, 0]], [[0, 0], [0, 0]]] for _ in range(16)]
            for k in ("post", "route", "bits")
        },
    }


def predictions():
    return {name: table({"alwaysS": 1, "eager": 2}.get(name, 0)) for name in g.ARMS}


def mark(p, indices, mode=0):
    for i in indices:
        p["bits"][i][mode][0] = [1, 1]


@patch.object(g.rh, "PANEL_ROWS", 4)
class Hand(unittest.TestCase):
    def test_schema(self):
        self.assertEqual(len(g.DIRECT), 16)
        self.assertEqual(len(g.REQUIRED["internal"]), 18)
        self.assertEqual(len(g.REQUIRED["full"]), 18)
        self.assertNotIn("full", g.ARCHITECTURES)
        self.assertNotIn("removed", g.REQUIRED["full"])
        self.assertNotIn("written", g.ARCHITECTURES)
        self.assertIn("fullOpposite", g.REQUIRED["full"])
        self.assertEqual(g.FLAG_COUNT, 1578)

    def test_shared_policy(self):
        pred = predictions()
        g._validate_predictions(pred)
        pred["direct"]["action"][0][0][0] = 1
        with self.assertRaisesRegex(ValueError, "Mismatched common"):
            g._validate_predictions(pred)
        pred["direct"]["action"][0][0][0] = 2
        with self.assertRaisesRegex(ValueError, "Only the eager"):
            g._validate_predictions(pred)

    def test_unrequested_channel(self):
        pred = predictions()
        pred["internal"]["route"][0][1][0][1] = 1
        with self.assertRaisesRegex(ValueError, "Unrequested"):
            g._validate_predictions(pred)

    def test_matched_endings(self):
        pred = predictions()
        # Selective fixes both keyword ending cases, then loses one
        # scope ending result. Full makes different decisions.
        for key in ("internal", "fold"):
            mark(pred[key], [12, 13])
            mark(pred[key], [15], 1)
            pred[key]["route"][12][0][0] = [1, 1]
        mark(pred["full"], [14, 15])
        with patch.object(g, "_observations", return_value=hand_cases()):
            report = g.grade({}, {}, pred)
        self.assertEqual((report["situations"], report["questions"]), (2, 32))
        self.assertEqual(
            (report["pairs"], report["modePairs"], report["wordingPairs"]), (16, 16, 8)
        )
        vs = report["vs"]["l2"]
        self.assertEqual(vs["matched"]["ending"], {"fixed": 2, "lost": 1, "net": 1})
        self.assertEqual(vs["matched"]["endingKeyword"]["net"], 2)
        self.assertEqual(vs["matched"]["endingScope"]["net"], -1)
        self.assertEqual(vs["endingLeaveToolMin"], -1)
        self.assertEqual(vs["after"]["leaveToolMin"], -1)
        self.assertEqual(vs["after"]["leaveMin"], -1)
        out = g.flags(report)
        self.assertTrue(
            out["endingBetter_l2"] and out["endingFixed_l2"] and out["endingLost_l2"]
        )
        self.assertTrue(
            out["endingKeywordBetter_l2"] and out["fullEndingScopeBetter_l2"]
        )
        self.assertFalse(out["endingScopeBetter_l2"] or out["endingScopeEqual_l2"])
        self.assertTrue(out["fullEndingKeywordEqual_l2"])
        self.assertTrue(out["foldAllEqual"] and out["usedWrite"])
        self.assertFalse(out["mainPass"] or out["fullPass"])
        self.assertEqual(len(out), g.FLAG_COUNT)
        self.assertTrue(all(type(v) is bool for v in out.values()))

    def test_full_is_diagnostic(self):
        pred = predictions()
        mark(pred["full"], range(16))
        with patch.object(g, "_observations", return_value=hand_cases()):
            out = g.flags(g.grade({}, {}, pred))
        self.assertTrue(out["fullPass"])
        self.assertFalse(out["mainPass"])

    def test_strict_tie_and_paired_win(self):
        pred = predictions()
        for k in ("internal", "written", "fold", "full"):
            mark(pred[k], range(16))
        with patch.object(g, "_observations", return_value=hand_cases()):
            out = g.flags(g.grade({}, {}, pred))
            self.assertTrue(out["mainPass"] and out["fullPass"])
            self.assertTrue(out["afterEqual_written"] and out["afterEqual_full"])
            self.assertTrue(out["wordingPairsAll"] and out["endingLeaveToolAll"])
            mark(pred["removed"], range(16))
            out = g.flags(g.grade({}, {}, pred))
            self.assertFalse(out["mainPass"])
            self.assertTrue(out["fullPass"] and out["afterEqual_removed"])
