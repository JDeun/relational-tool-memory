import unittest
from unittest.mock import patch

import rtm_repair_memodaydory_goldeneye_grade as g
from rtm_repair_memodaydory_pochard_grade import Case


def table(action=0):
    """One hand-written situation with two languages and two wordings."""
    return {
        "base": [[0, 0] for _ in range(4)],
        "early": [[[0, 0], [0, 0]] for _ in range(4)],
        "action": [[[action, action], [action, action]] for _ in range(4)],
        **{
            k: [[[[0, 0], [0, 0]], [[0, 0], [0, 0]]] for _ in range(4)]
            for k in ("bits", "post", "route")
        },
    }


def case(language, mode):
    return Case(
        language,
        mode,
        (0, 1, 0, 0, language, 0, 1, 0),
        0,
        1 - mode,
        (1, 1 - mode, mode),
        (0, 1, 1, 0),
        "weakNegative" if mode else "strongPositive",
    )


class Hand(unittest.TestCase):
    @patch.object(g, "PANEL_ROWS", 2)
    def test_unasked(self):
        for k in ("bits", "post", "route"):
            pred = table()
            pred[k][-1][1][1][1] = 1
            with self.assertRaisesRegex(ValueError, "Unrequested"):
                g._validate_table("internal", pred)

    @patch.object(g, "PANEL_ROWS", 2)
    def test_policy(self):
        for method, act in (
            ("stop", 2),
            ("noSource", 1),
            ("alwaysS", 0),
            ("alwaysBest", 0),
        ):
            with self.assertRaisesRegex(ValueError, "Invalid action"):
                g._validate_table(method, table(act))

    def test_probe_reads_own_signal(self):
        pred = table(1)
        pred["post"][0][0][0][1] = 1
        pred["bits"][0][0][0][1] = 1
        pred["route"][0][0][0][1] = 2
        event = case(0, 0)
        self.assertEqual(g._read(event, pred), (0, 0, 1, 1, 1, 2))
        pred["action"][0][0][0] = 3
        self.assertEqual(g._read(event, pred), (0, 0, 0, 0, 3, 0))

    @patch.object(g, "PANEL_ROWS", 2)
    def test_shared_case_own_wording(self):
        events = [case(i, m) for i in (0, 1) for m in (0, 1)]
        preds = {name: table(g.ALLOWED.get(name, (0,))[0]) for name in g.ARMS}
        for key in ("internal", "fold"):
            p = preds[key]
            # Both familiar rows and only the English unseen row are fixed.
            for i in range(3):
                p["action"][i][0][0] = 1
                p["bits"][i][0][0] = [0, 1]
            p["post"][0][0][0] = [0, 1]
            p["route"][1][0][0] = [0, 1]
            p["route"][2][0][0] = [0, 2]
        with patch.object(g, "_observations", return_value=events):
            report = g.grade({}, {}, preds)
        self.assertEqual(report["situations"], 1)
        self.assertEqual(report["questions"], 8)
        r = report["arms"]["internal"]
        self.assertEqual((r["early"], r["post"], r["after"]), (4, 5, 7))
        self.assertEqual((r["pairs"], r["modePairs"], r["wordingPairs"]), (3, 3, 3))
        self.assertEqual((r["familiar"], r["unseen"]), (4, 3))
        self.assertEqual(r["utility64"]["after"], 64 * 7 - 3)
        self.assertEqual(r["panels"]["strongPositive"]["deep"], 2)
        self.assertEqual(r["panels"]["unseen/strongPositive"]["size"], 2)
        changes = r["panels"]["all"]["changes"]
        self.assertEqual(changes["inspection"]["utilityChange64"], 61)
        self.assertEqual(changes["computation"]["utilityChange64"], 128)
        self.assertEqual(report["vs"]["emb"]["after"]["leaveMin"], 0)
        self.assertEqual(report["vs"]["emb"]["after"]["leaveToolMin"], 0)
        self.assertEqual(report["factorial"]["familiar"]["interaction"], 2)
        self.assertEqual(report["factorial"]["unseen"]["interaction"], 1)
        out = g.flags(report)
        self.assertEqual(len(out), g.FLAG_COUNT)
        self.assertLessEqual(g.FLAG_COUNT, 700)
        self.assertTrue(all(type(v) is bool for v in out.values()))
        self.assertTrue(out["foldAllEqual"] and out["afterAll"])
        self.assertTrue(out["computationFixed_unseen"])
        self.assertTrue(out["weakHitsEqual_weakNegative_noSource"])
        self.assertFalse(out["mainPass"] or out["leaveAll"])
        self.assertNotIn("afterBetter_fold", out)

    @patch.object(g, "PANEL_ROWS", 2)
    def test_missing_language_rejected(self):
        events = [case(0, 0), case(0, 1)]
        with self.assertRaises(ValueError):
            g._links(events)

    def test_independent_gate(self):
        self.assertEqual(len(g.ARCHITECTURES), 14)
        self.assertNotIn("fold", g.ARCHITECTURES)
        self.assertNotIn("fold", g.POLICIES)
