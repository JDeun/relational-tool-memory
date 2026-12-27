import unittest
from unittest.mock import patch

import rtm_repair_memodaydory_dunnock_grade as g
from rtm_repair_memodaydory_pochard_grade import Case


def cases():
    """Two tools. Flip A for the first and B for the second."""
    out = []
    for index, tool in enumerate((0, 5)):
        for bit in (0, 1):
            a, b = (bit, 0) if index == 0 else (0, bit)
            for ko in (0, 1):
                row = index * 4 + 2 * bit + ko
                for mode in (0, 1):
                    odd = index == mode == 0
                    out.append(
                        Case(
                            row,
                            mode,
                            (tool, a, b, 0, ko, 0, 1, 0),
                            0,
                            (a, b)[mode],
                            (a ^ b, 1 - mode, mode),
                            (mode, mode ^ (bit if odd else 0), a, b),
                            "strongPositive" if odd else "weakNegative",
                        )
                    )
    return out


def table(action):
    return {
        "base": [[0, 0] for _ in range(32)],
        "early": [[[0, 0], [0, 0]] for _ in range(32)],
        "action": [[[action, action], [action, action]] for _ in range(32)],
        **{
            k: [[[[0, 0], [0, 0]], [[0, 0], [0, 0]]] for _ in range(32)]
            for k in ("post", "route", "bits")
        },
    }


def predictions():
    return {
        name: table({"alwaysS": 1, "context": 3, "stop": 0}.get(name, 2))
        for name in g.ARMS
    }


def fix(p):
    for panel in range(4):
        for index in (0, 1):
            for ko in (0, 1):
                row = panel * 8 + 4 * index + 2 + ko
                p["bits"][row][index][index] = [1, 1]


@patch.object(g.rh, "PANEL_ROWS", 8)
class Hand(unittest.TestCase):
    def test_common_policy(self):
        pred = predictions()
        g._validate_predictions(pred)
        pred["finish"]["action"][0][1][0] = 3
        with self.assertRaisesRegex(ValueError, "common"):
            g._validate_predictions(pred)

    def test_no_unrequested_response(self):
        pred = predictions()
        pred["stop"]["route"][0][0][1] = [0, 1]
        with self.assertRaisesRegex(ValueError, "Unrequested"):
            g._validate_predictions(pred)

    def test_panel_matching(self):
        rows = [c._replace(row=c.row + 8 * j) for j in range(4) for c in cases()]
        paired, blocks = g._minimal(rows[::-1])
        self.assertEqual(len(blocks), 2)
        self.assertEqual(len(paired["minimalPairs"]), 32)
        self.assertEqual(len(paired["minimalChanged"]), 16)
        self.assertEqual(len(paired["minimalStable"]), 16)
        self.assertEqual(len(paired["minimalMatched"]), 24)
        self.assertEqual(len(paired["matchedChanged"]), 8)
        self.assertEqual(len(paired["matchedStable"]), 16)
        self.assertEqual(len(paired["sourceErrorDiffers"]), 8)

    def test_unbalanced_masks(self):
        rows = [c._replace(row=c.row + 8 * j) for j in range(4) for c in cases()]
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            g._minimal(rows[:-1])
        for bad, pattern in (
            (rows[0]._replace(meta=(*rows[0].meta[:-1], 1)), "style"),
            (rows[0]._replace(signal=(1, 0, 0, 0)), "measurement"),
            (rows[0]._replace(signal=(0, 0, 1, 0)), "measurement"),
            (rows[0]._replace(signal=(0, 1, 0, 0)), "unmatched inspection"),
            (rows[0]._replace(target=1), "intervention"),
        ):
            with self.assertRaisesRegex(ValueError, pattern):
                g._minimal([bad, *rows[1:]])

    def test_joint_hits_leave_pairs_and_gates(self):
        pred = predictions()
        for key in ("internal", "hidden"):
            fix(pred[key])
        with patch.object(g, "_observations", return_value=cases()):
            summary = g.grade({}, {}, pred)
        self.assertEqual(summary["questions"], 64)
        self.assertEqual(summary["situations"], 4)
        self.assertEqual(summary["underlyingPairs"], 2)
        self.assertEqual(summary["arms"]["internal"]["minimalPairs"], 32)
        self.assertEqual(summary["arms"]["finish"]["minimalPairs"], 16)
        versus = summary["vs"]["finish"]
        self.assertEqual(versus["matched"]["minimalChanged"]["fixed"], 16)
        self.assertEqual(versus["matched"]["minimalMatched"]["fixed"], 8)
        self.assertEqual(versus["matched"]["minimalStable"]["net"], 0)
        self.assertEqual(versus["leavePairMin"], 8)
        flags = g.flags(summary)
        self.assertEqual(len(flags), g.FLAG_COUNT)
        self.assertLess(g.FLAG_COUNT, 3600)
        self.assertTrue(all(type(v) is bool for v in flags.values()))
        self.assertTrue(flags["mainPass"] and not flags["fullPass"])
        self.assertTrue(flags["minimalPairsEqual_hidden"])
        self.assertTrue(flags["minimalMatchedBetter_finish"])
        self.assertTrue(flags["fullMinimalStableEqual_finish"])
        self.assertTrue(flags["leavePairAll"])
        self.assertTrue(flags["usedCommand"])
        self.assertFalse(flags["foldAllEqual"])
        fix(pred["fold"])
        with patch.object(g, "_observations", return_value=cases()):
            self.assertFalse(g.flags(g.grade({}, {}, pred))["mainPass"])

    def test_adaptive_direct_is_required(self):
        pred = predictions()
        for key in ("internal", "fold", "full", "adaptive4"):
            fix(pred[key])
        with patch.object(g, "_observations", return_value=cases()):
            out = g.flags(g.grade({}, {}, pred))
        self.assertTrue(out["minimalPairsEqual_adaptive4"])
        self.assertFalse(out["mainPass"] or out["fullPass"])
