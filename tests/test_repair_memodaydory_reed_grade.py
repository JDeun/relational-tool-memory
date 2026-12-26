"""One handwritten tool for REED scorer checks."""

import unittest

import rtm_repair_memodaydory_reed_grade as reed


def _toy():
    shared, independent = [0, 1, 0], [1, 1, 0]
    targets = {
        "roles": [
            list(map(int, s))
            for s in (
                "0000",
                "0001",
                "0010",
                "0011",
                "0100",
                "0101",
                "0110",
                "0111",
                "1000",
                "1001",
                "1010",
                "1011",
                "1100",
                "1101",
                "1110",
                "1111",
            )
        ],
        "calls": [[shared, [1, 0, 1]]] * 8 + [[shared, independent]] * 8,
    }
    streams = {
        "position": "0011001100110011",
        "front": "0000001111001111",
        "back": "0000110000111111",
        "merged": "0000000000000000",
        "chosen": "0000000011111111",
    }
    return targets, streams


def _check(targets, streams):
    score = reed._score(reed._validate(targets), streams)
    return score, reed.flags({"scores": dict.fromkeys(reed.ARMS, score)})["embed"]


class Reed(unittest.TestCase):
    def test_perfect_routing(self):
        score, flags = _check(*_toy())
        for key in ("front", "back", "chosen", "oracle", "position"):
            self.assertEqual(score[key], 16)
        self.assertEqual(score["chosenVsMergedFixed"], 8)
        self.assertEqual(score["chosenVsMergedLost"], 0)
        self.assertEqual(score["pairs"]["noticeFlips"]["merged"], 0)
        self.assertTrue(all(type(x) is bool for x in flags.values()))
        self.assertEqual(
            {k for k, v in flags.items() if not v},
            {"mergedBoth90", "strictLeaveOneTool", "oracleBeatsChosen"},
        )

    def test_one_wrong_position(self):
        targets, streams = _toy()
        streams["position"] = "0011101100110011"
        streams["chosen"] = "0000100011111111"
        score, flags = _check(targets, streams)
        self.assertEqual(score["oracleVsChosenFixed"], 1)
        self.assertEqual(score["chosenVsMergedLost"], 1)
        self.assertTrue(flags["position90"])
        self.assertTrue(flags["oracleBeatsChosen"])
        for key in ("nuisanceInvariant", "orderInvariant", "noticeFlips"):
            self.assertEqual(score["pairs"][key]["chosen"], 7)
            self.assertFalse(flags[key])
        self.assertFalse(flags["chosenBoth90"])
        self.assertFalse(flags["chosenConflictBoth90"])

    def test_invalid(self):
        targets, streams = _toy()
        with self.assertRaises(ValueError):
            reed.grade(targets, dict.fromkeys(reed.ARMS, streams))
        with self.assertRaises(ValueError):
            _check(targets, dict(streams, chosen="0" * 16))
        targets["calls"][0] = [[0, 1, 0], [0, 0, 1]]
        with self.assertRaises(ValueError):
            reed._validate(targets)
        with self.assertRaises(ValueError):
            reed._shared([0, 1, 1])
