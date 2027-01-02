"""Four handwritten LUFF situations. No device generation or stored panels."""

import json
import unittest

import rtm_repair_memodaydory_luff_grade as lu


def toy():
    # Active value, other value, negation and correction precede the two
    # rendering fields. Tool 0 has a weak prior, tool 1 a strong prior.
    meta = []
    for front, ko in ((0, 0), (1, 1), (1, 0), (0, 1)):
        meta.extend(
            [
                [0, 1, 0, 0, 0, front, ko, 0, 1, 0],
                [0, 0, 1, 1, 1, front, ko, 0, 1, 1],
                [1, 0, 0, 1, 0, front, ko, 1, 0, 1],
                [1, 1, 1, 0, 1, front, ko, 1, 0, 0],
            ]
        )
    pred = {
        "bits": "1010" * 4,
        "flip": "0101" * 4,
        "ask": "1100" * 4,
        "role": "0011" * 4,
        "prior": "1100" * 4,
        "weak": "1100" * 4,
    }
    controls = {
        name: {**pred, "bits": "1111" * 4, "flip": "1111" * 4, "ask": "0000" * 4}
        for name in lu.ARMS
    }
    controls["internal"] = pred
    return meta, [0] * 16, [0, 0, 1, 0] * 4, {0: 1, 1: 0}, controls


class Luff(unittest.TestCase):
    def test_confirm_with_noisy_signal_not_answer(self):
        s = lu._score(*toy())
        arm = s["arms"]["internal"]
        self.assertEqual(
            (arm["past"], arm["actual"], arm["after"], arm["always"]), (16, 8, 8, 12)
        )
        self.assertEqual((arm["fixedByAsk"], arm["lostByAsk"]), (4, 4))
        self.assertEqual((arm["calls"], arm["alwaysCalls"]), (48, 96))
        self.assertEqual(arm["languagePairs"]["after"], 4)
        self.assertEqual(arm["allFour"]["past"], 4)
        self.assertEqual(arm["groups"]["probeError"]["1"]["lostByAsk"], 4)
        self.assertEqual(arm["groups"]["back"]["0"]["rows"], 8)
        self.assertEqual(arm["groups"]["drift"]["1"]["rows"], 8)
        diff = s["vs"]["zero"]["after"]
        self.assertEqual((diff["fixed"], diff["lost"]), (8, 0))
        self.assertEqual(diff["leaveSituationMin"], 4)
        self.assertEqual(diff["leaveToolMin"], 4)
        flags = lu.flags(json.loads(json.dumps(s)))
        self.assertLess(len(flags), 100)
        self.assertTrue(all(type(x) is bool for x in flags.values()))
        for k in (
            "flipAll_internal",
            "actualOrderInvariant",
            "afterOrderInvariant",
            "past90Both_internal",
            "roleCorrectAll",
            "priorCorrectAll",
            "afterLeaveToolAll",
        ):
            self.assertTrue(flags[k], k)
        for k in ("askImproved_internal", "atLeastAlways_internal", "flipAll_direct2"):
            self.assertFalse(flags[k], k)

    def test_decisions_sealed_and_row_local(self):
        args = toy()
        arm = args[-1]["internal"]
        arm["ask"] = "0" + arm["ask"][1:]
        with self.assertRaises(ValueError):
            lu._score(*args)
        arm["flip"] = "1" + arm["flip"][1:]
        s = lu._score(*args)
        self.assertEqual(s["arms"]["internal"]["after"], 7)
        self.assertFalse(lu.flags(s)["afterOrderInvariant"])
        self.assertFalse(lu.flags(s)["asksOrderInvariant"])
        self.assertTrue(lu.flags(s)["actualOrderInvariant"])

    def test_current_measurement(self):
        self.assertEqual(lu._change([[0, 1, 0], [1, 0, 1]]), 0)
        self.assertEqual(lu._change([[0, 1, 0], [1, 1, 0]]), 1)
        with self.assertRaises(ValueError):
            lu._change([[1, 0, 0], [0, 0, 1]])
        with self.assertRaises(ValueError):
            lu.grade({"meta": [], "calls": []}, {"probes": []}, {})
