"""Small synthetic panels only. No model, worker, files or full split."""

import json
import unittest
from unittest.mock import patch

import rtm_repair_memodaydory_duet_grade as grade


def fixture():
    rows = []
    for x_bit, other_bit in ((1, 1), (1, 0), (0, 1), (0, 0)):
        rows.append(
            {
                "x": 3,
                "past": [[0, 0, 0], [0, 1, 0], [3, 0, 0]],
                "probes": [
                    [[19, 0, 0], [19, 1, x_bit]],
                    [[21, 0, 0], [21, 1, other_bit]],
                    [[31, 0, 0], [31, 1, 1]],
                ],
                "chosen": 19,
            }
        )
    labels = [1, 1, 0, 0]
    pred = {arm: {"bits": "00000000", "defer": "11111111"} for arm in grade.ARMS}
    scores = {arm: 0.25 for arm in grade.ARMS}
    for arm in ("chosen", "folded", "restored", "posterior"):
        pred[arm] = {"bits": "11110000", "defer": "00000000"}
        scores[arm] = 0.0004
    scores["posterior"] = 0.0
    pred["edited"] = {"bits": "00001111", "defer": "00000000"}
    scores["edited"] = 0.9604
    stats = {
        "restored": True,
        "stateRestored": True,
        "scoreRestored": True,
        "stateChanged": True,
        "shiftRestored": True,
        "foldError": 0.0,
        "foldBitChanges": 0,
        "tangentError": 4.0,
        "tangentBitChanges": 4,
        "brier": scores,
    }
    return rows, labels, pred, stats


def score(rows, labels, pred, stats):
    tools = [40] * len(rows)
    return grade._seed(
        rows, labels, tools, grade._pairs(rows, labels, tools), pred, stats
    )


class TestPublicGrade(unittest.TestCase):
    def test_perfect_and_tangent(self):
        result = score(*fixture())
        self.assertTrue(result["mechanism"])
        self.assertTrue(result["pairLoss"])
        chosen, tangent = result["arms"]["chosen"], result["arms"]["tangent"]
        self.assertEqual(chosen["correct"], 8)
        self.assertEqual(chosen["pairsBothCorrect"], 4)
        self.assertEqual(chosen["pairsBothLanguagesCorrect"], 2)
        self.assertEqual(chosen["language"]["ko"]["pairsBothCorrect"], 2)
        self.assertEqual(chosen["byTool"], {"40": 8})
        self.assertEqual(chosen["leaveOneToolOut"], {"40": 0})
        self.assertEqual(tangent["pairsBothCorrect"], 0)
        self.assertEqual(tangent["agreeChosen"], 4)
        self.assertEqual(tangent["lostVsChosen"], 4)
        self.assertEqual(tangent["answeredCorrect"], 0)
        self.assertEqual(result["editedFlipsToOppositeTruth"], 8)

    def test_bad_validation_panel_and_both_seed_rule(self):
        rows, labels, p, s = fixture()
        _, _, q, u = fixture()
        u["restored"] = u["stateRestored"] = False
        q["single"] = q["chosen"].copy()
        u["brier"]["single"] = u["brier"]["chosen"]
        pred = dict(zip(grade.SEEDS, (p, q), strict=True))
        stats = dict(zip(grade.SEEDS, (s, u), strict=True))
        with self.assertRaises(ValueError):
            grade.grade(rows, labels, pred, stats)
        with patch.object(grade, "audit", return_value={"matchedPairs": 2}):
            result = grade.grade(rows, labels, pred, stats)
            json.dumps(result, allow_nan=False)
            self.assertTrue(result["seeds"]["991002"]["checks"]["publicRestored"])
            self.assertFalse(result["mechanism"])
            self.assertFalse(result["pairLoss"])
            self.assertFalse(result["adopted"])
            with self.assertRaises(ValueError):
                grade.grade(rows, labels, {"991001": p}, stats)

    def test_brier_tiebreak_and_uninformative_probe_gate(self):
        rows, labels, p, s = fixture()
        p["single"] = p["chosen"].copy()
        s["brier"]["single"] = 0.01
        p["irrelevant"]["defer"] = "00000000"
        s["brier"]["irrelevant"] = 0.4
        result = score(rows, labels, p, s)
        self.assertFalse(result["mechanism"])
        self.assertFalse(result["checks"]["irrelevant"])
        self.assertTrue(result["pairLoss"])

    def test_edited_must_match_other_world(self):
        rows, labels, p, s = fixture()
        p["edited"] = p["chosen"].copy()
        with self.assertRaisesRegex(ValueError, "opposite history"):
            score(rows, labels, p, s)

    def test_no_hidden_information(self):
        rows, labels, p, s = fixture()
        p["orthogonal"]["bits"] = "11110000"
        with self.assertRaisesRegex(ValueError, "identical evidence"):
            score(rows, labels, p, s)
        rows[0]["probes"][1][1][2] = 0
        with self.assertRaisesRegex(ValueError, "exactly two worlds"):
            score(rows, labels, p, s)

    def test_public_private_discrepancies(self):
        for key, value in (
            ("foldError", float("nan")),
            ("stateChanged", 1),
            ("shiftRestored", "yes"),
            ("restored", False),
            ("tangentBitChanges", 0),
            ("foldBitChanges", False),
        ):
            rows, labels, p, s = fixture()
            s[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                score(rows, labels, p, s)
        for arm, value in (
            ("chosen", 0.4),
            ("restored", 0.03),
            ("posterior", 0.001),
            ("orthogonal", 0.0),
            ("zero", 0.24),
            ("memory", float("inf")),
        ):
            rows, labels, p, s = fixture()
            s["brier"][arm] = value
            with self.subTest(arm=arm), self.assertRaises(ValueError):
                score(rows, labels, p, s)

    def test_strict_bitstrings(self):
        for bad in ("", "0000000x", "0" * 9, [0] * 8, 0):
            rows, labels, p, s = fixture()
            p["reverse"]["defer"] = bad
            with self.assertRaisesRegex(ValueError, "bitstring"):
                score(rows, labels, p, s)
        rows, labels, p, s = fixture()
        p["unexpected"] = p["zero"].copy()
        with self.assertRaises(ValueError):
            score(rows, labels, p, s)

    def test_threshold_endpoints(self):
        # Deferral includes 1/4 and 3/4. The 1/2 tie predicts zero.
        grade._check_brier(1 / 16, [True], [True])
        grade._check_brier(9 / 16, [False], [True])
        grade._check_brier(1 / 4, [True, False], [True, True])
        with self.assertRaises(ValueError):
            grade._check_brier(0.55, [False], [False])
