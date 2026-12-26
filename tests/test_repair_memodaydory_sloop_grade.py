"""Off-grid SLOOP checks. Four hand-authored situations and four variants each."""

import json
import unittest

import rtm_repair_memodaydory_sloop_grade as sloop


class Sloop(unittest.TestCase):
    def setUp(self):
        cases = ([0, 1, 0, 1, 0], [0, 1, 1, 0, 1], [1, 0, 0, 0, 1], [1, 0, 1, 1, 0])
        self.meta = [
            case + [p, ko]
            for p, ko in ((0, 0), (0, 1), (1, 1), (1, 0))
            for case in cases
        ]
        self.truth = [1, 0, 0, 1] * 4
        self.pred = {a: {"bits": "0" * 16, "ask": "1" * 16} for a in sloop.ARMS}
        self.pred["internal"] = {"bits": "1100" * 4, "ask": "0100" + "0" * 12}

    def test_ask_is_row_local_and_billed(self):
        s = sloop._score(self.meta, self.truth, self.pred)
        self.assertEqual((s["situations"], s["languagePairs"]), (4, 8))
        a = s["arms"]["internal"]
        self.assertEqual((a["actual"], a["notice"], a["after"]), (8, 16, 9))
        self.assertEqual((a["asks"], a["calls"]), (1, 6))
        self.assertEqual(a["languagePairs"], {"notice": 8, "actual": 4, "after": 4})
        self.assertEqual(a["allFour"], {"notice": 4, "actual": 2, "after": 2})
        self.assertEqual(s["arms"]["zero"]["calls"], 96)
        self.assertEqual(s["arms"]["zero"]["redundantAsks"], 8)
        diff = s["vs"]["zero"]["actual"]
        self.assertEqual((diff["fixed"], diff["lost"]), (4, 4))
        self.assertEqual(diff["leaveSituationMin"], -4)
        self.assertEqual(diff["leaveToolMin"], 0)
        self.assertEqual(diff["groups"]["noticeError"]["1"]["lost"], 4)
        self.assertEqual(diff["groups"]["negation"]["1"]["fixed"], 4)
        self.assertEqual(diff["groups"]["ko"]["0"]["fixed"], 2)
        self.assertEqual(diff["groups"]["position"]["1"]["lost"], 2)
        self.assertEqual(diff["groups"]["actual"]["1"]["net"], 4)
        out = sloop.flags(json.loads(json.dumps(s)))
        self.assertTrue(all(type(x) is bool for x in out.values()))
        self.assertTrue(out["notice90Both_internal"])
        self.assertFalse(out["notice90Both_zero"])
        self.assertTrue(out["notice90Conflict"])
        self.assertTrue(out["noticePairsAll"])
        self.assertTrue(out["noticeFourAll"])
        self.assertTrue(out["fewerAsks_zero"])
        self.assertFalse(out["actualBetter_zero"])
        self.assertFalse(out["afterBetter_zero"])
        self.assertFalse(out["actualLeaveSituationAll"])
        self.assertFalse(out["actualNoTypeLossAll"])

    def test_leave_one_is_strict(self):
        self.pred["internal"] = {"bits": "1001" * 4, "ask": "0" * 16}
        self.pred["front"] = {"bits": "0001" * 4, "ask": "0" * 16}
        s = sloop._score(self.meta, self.truth, self.pred)
        out = sloop.flags(s)
        self.assertTrue(out["actualBetter_front"])
        self.assertFalse(out["actualLeaveSituationAll"])
        self.assertFalse(out["actualLeaveToolAll"])
        self.assertFalse(out["fewerAsks_front"])
        self.assertTrue(out["actualNoTypeLossAll"])
        self.assertEqual(s["vs"]["front"]["actual"]["leaveSituationMin"], 0)
        self.assertTrue(sloop._notice90({"rows": 10, "notice": 9}))

    def test_calls_and_validation(self):
        self.assertEqual(sloop._change([[0, 1, 0], [1, 0, 1]]), 0)
        self.assertEqual(sloop._change([[0, 1, 0], [1, 1, 0]]), 1)
        with self.assertRaises(ValueError):
            sloop._change([[0, 0, 0], [0, 0, 1]])
        with self.assertRaises(ValueError):
            sloop.grade({"meta": self.meta, "calls": []}, self.pred)
        self.pred["back"]["bits"] = "x" * 16
        with self.assertRaises(ValueError):
            sloop._score(self.meta, self.truth, self.pred)
