"""Handwritten two-mode examples, with no generated scenario panels."""

import json
import unittest

import rtm_repair_memodaydory_cleat_grade as cleat
import rtm_repair_memodaydory_luff_grade as luff


def _toy():
    # One device, two settings (A,B)=(1,0) then (0,0). Slot, polarity
    # and weak status reverse between the two modes. U is 1,0,0,1.
    meta = []
    for front, ko in ((0, 0), (1, 1), (1, 0), (0, 1)):
        meta.extend(
            [
                [0, 1, 0, 0, 0, front, ko, 0, 1, 0],
                [1, 0, 1, 0, 0, front, ko, 1, 0, 0],
                [0, 0, 0, 1, 1, front, ko, 0, 1, 1],
                [1, 0, 0, 1, 1, front, ko, 1, 0, 1],
            ]
        )
    shared = {"prior": "1010" * 4, "role": "0101" * 4, "weak": "1010" * 4}
    arms = {
        k: {**shared, "bits": "0" * 16, "flip": "0" * 16, "ask": "0" * 16}
        for k in cleat.ARMS
    }
    arms["internal"] = {
        **shared,
        "bits": "1101" * 4,
        "flip": "0010" * 4,
        "ask": "1010" * 4,
    }
    return meta, [0, 1, 0, 0] * 4, [1, 1, 1, 0] * 4, {0: 1, 1: 0}, arms


class CleatGrade(unittest.TestCase):
    def test_probe_is_drift_not_polarity(self):
        report = cleat._score(*_toy())
        arm = report["arms"]["internal"]
        self.assertEqual(
            (arm["past"], arm["actual"], arm["after"], arm["always"]), (16, 8, 8, 4)
        )
        self.assertEqual(
            (arm["fixedByAsk"], arm["lostByAsk"], arm["usedFlip"]), (4, 4, 8)
        )
        self.assertEqual(arm["groups"]["probeError"]["1"]["lostByAsk"], 4)
        self.assertEqual(arm["groups"]["probeError"]["0"]["rows"], 4)
        self.assertEqual(arm["groups"]["mode"]["1"]["actual"], 4)
        self.assertEqual(arm["groups"]["t"]["0"]["rows"], 8)
        self.assertEqual(arm["groups"]["tool"]["0"]["rows"], 16)
        self.assertEqual(report["vs"]["single"]["past"]["leaveToolMin"], 0)
        args = _toy()
        for pred in args[-1].values():
            pred["prior"] = "0101" * 4
        wrong = cleat._score(*args)["arms"]["internal"]
        self.assertEqual(wrong["priorCorrect"], 0)
        for key in ("after", "always", "fixedByAsk", "lostByAsk"):
            self.assertEqual(wrong[key], arm[key])

    def test_matched_physical_settings_and_flags(self):
        args = _toy()
        summary = cleat._score(*args)
        self.assertEqual((summary["modePairs"], summary["rolePairs"]), (8, 4))
        internal = summary["arms"]["internal"]
        self.assertEqual(internal["modePairs"]["past"], 8)
        self.assertEqual(internal["rolePairs"]["past"], 4)
        public = cleat.flags(json.loads(json.dumps(summary)))
        self.assertEqual(len(public), 167)
        self.assertTrue(all(type(v) is bool for v in public.values()))
        self.assertTrue(set(luff.flags(summary)).issubset(public))
        self.assertTrue(public["pastModePairsAll"])
        self.assertTrue(public["pastEqualPairsAll"])
        self.assertTrue(public["modeFlipWhenEqual"])
        self.assertTrue(public["modeSameWhenDifferent"])
        self.assertTrue(public["pastRolePairsAll"])
        # This comparator matches both modes exactly when A and B differ.
        args[-1]["single"].update(bits="1100" * 4, flip="1100" * 4)
        flags = cleat.flags(cleat._score(*args))
        self.assertTrue(flags["pastModePairsBetter_single"])
        self.assertFalse(flags["pastRolePairsBetter_single"])
        self.assertFalse(flags["pastRolePairsAll"])

    def test_bad_estimates_and_unsealed_confirmation(self):
        for key in ("role", "weak", "prior", "ask"):
            args = _toy()
            args[-1]["channel"][key] = "1" * 16
            with self.assertRaises(ValueError):
                cleat._score(*args)
        args = _toy()
        args[0][1][1] = 1
        with self.assertRaises(ValueError):
            cleat._score(*args)
        with self.assertRaises(ValueError):
            cleat.grade({"meta": [], "calls": []}, {"probes": []}, {})

    def test_separate_errors_between_modes(self):
        args = _toy()
        args[-1]["internal"].update(bits="1001" * 4, flip="0110" * 4)
        result = cleat._score(*args)["arms"]["internal"]
        self.assertEqual(result["modePairs"]["past"], 4)
        self.assertEqual(result["rolePairs"]["past"], 0)
