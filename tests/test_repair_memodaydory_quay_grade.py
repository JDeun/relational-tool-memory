"""Handwritten, two-world QUAY tests, independent of all generated panels."""

import json
import unittest
from unittest.mock import patch

import rtm_repair_memodaydory_quay_grade as quay


def toy():
    # Unanimous, incorrect links and a five-remove history. Then a split,
    # correct vote with a tied request history. The first pair changes labels.
    history = [
        {
            "links": [[0, 0], [1, 1], [0, 0]],
            "requests": [1, 1, 1, 1, 0, 1],
            "anchor": 0,
            "old": [],
        },
        {
            "links": [[0, 1], [1, 1], [0, 0]],
            "requests": [1, 0, 1, 0, 1, 0],
            "anchor": 1,
            "old": [],
        },
    ]
    targets = [
        {"orientation": 1, "ambiguous": 1, "outcomes": [0, 1]},
        {"orientation": 0, "ambiguous": 0, "outcomes": [1, 1]},
    ]
    lanes = (
        "11001100110000" * 2
        + "00110011001111" * 2
        + "00110011001100" * 2
        + "11001100110011" * 2
    )
    labels = lanes[:56] + "1" * 56
    actions, forecasts, stats = {}, {}, {}
    for seed in quay.SEEDS:
        acts = {k: lanes for k in quay.CHOICE_ARMS}
        acts["fixed"] = "0" * 112
        acts["upper"] = "0" * 112
        acts["uniform"] = acts["erased"] = acts["withdrawn"] = "1" * 112
        actions[seed] = acts
        forecasts[seed] = {k: {"bits": labels, "defer": "1" * 112} for k in quay.ARMS}
        brier = {k: 0.12 for k in quay.ARMS}
        brier.update(
            fixed=0.13, uniform=0.125, withdrawn=0.125, erased=0.125, late=0.13
        )
        stats[seed] = {
            "foldExact": True,
            "generalIdentity": True,
            "restored": True,
            "withdrawn": True,
            "brier": brier,
            "extra": 5,
        }
    return history, targets, actions, forecasts, stats


def flip(bits, i):
    return bits[:i] + str(1 - int(bits[i])) + bits[i + 1 :]


@patch.multiple(quay, _TOOLS=("8", "9"), _WORLDS_PER_TOOL=1)
class TestQuay(unittest.TestCase):
    def test_flip_orientation_and_equal_outcomes(self):
        result = quay.grade(*toy())
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["rows"], 112)
        self.assertTrue(result["mechanism"])
        self.assertFalse(result["strictAccuracy"])
        seed = result["seeds"]["992501"]
        self.assertGreater(seed["vsLate"]["brierGain"], 0)
        self.assertEqual(seed["choices"]["upper"]["explicitMatches"], 48)
        self.assertEqual(seed["choices"]["internal"]["explicitTotal"], 96)
        self.assertEqual(
            seed["choices"]["internal"]["bindingPairs"]["same"]["flips"], 28
        )
        score = seed["scores"]["internal"]
        self.assertEqual(score["correct"], 112)
        self.assertEqual(score["pairedCorrect"], 56)
        self.assertEqual(
            score["bindingPairs"]["opposite"],
            {"bothCorrect": 28, "flips": 28, "pairs": 28},
        )
        self.assertEqual(score["bindingPairs"]["same"]["flips"], 0)
        self.assertEqual(score["byRole"]["ambiguous"]["total"], 16)
        self.assertEqual(score["byRequestMajority"]["match"]["total"], 32)
        self.assertEqual(score["byRequestMajority"]["oppose"]["total"], 24)
        self.assertEqual(score["byRequestMajority"]["tie"]["total"], 56)

    def test_signal_and_held_out_groups(self):
        args = toy()
        p = args[3]["992502"]["linear"]
        p["bits"] = flip(p["bits"], 7)  # First world's correction/remove in Korean
        seed = quay.grade(*args)["seeds"]["992502"]
        score = seed["scores"]["linear"]
        for field, key in (
            ("byForm", "correction"),
            ("byRole", "remove"),
            ("byType", "correctionRemove"),
            ("byLanguage", "ko"),
            ("bySignal", "unanimous"),
            ("byLinkMajority", "wrong"),
            ("byTool", "8"),
            ("byRequestMajority", "match"),
        ):
            self.assertEqual(score[field][key]["fixedByInternal"], 1)
        self.assertEqual(score["bySignal"]["split"]["correct"], 56)
        self.assertEqual(score["byLinkMajority"]["right"]["correct"], 56)
        self.assertEqual(score["nuisanceBitChanges"], 1)
        self.assertEqual(score["bindingPairs"]["opposite"]["flips"], 27)
        self.assertEqual(score["pairedCorrect"], 55)
        comparison = seed["accuracyByControl"]["linear"]
        self.assertEqual(comparison["correctGain"], 1)
        self.assertFalse(comparison["strict"])
        self.assertEqual(comparison["leaveOneToolOut"], {"8": 0, "9": 1})

    def test_strict_superiority_is_separate_from_equivalence(self):
        args = toy()
        for seed in quay.SEEDS:
            for arm in ("folded", "direct", "joint", "linear", "late"):
                p = args[3][seed][arm]
                p["bits"] = flip(flip(p["bits"], 10), 66)
        result = quay.grade(*args)
        self.assertTrue(result["strictAccuracy"])
        self.assertFalse(result["mechanism"])
        self.assertFalse(result["seeds"]["992502"]["criteria"]["foldExact"])
        args[3]["992502"]["folded"] = args[3]["992502"]["internal"]
        self.assertFalse(quay.grade(*args)["strictAccuracy"])

    def test_nuisance_offsets(self):
        for field, key in (
            ("action", "nuisanceActions"),
            ("bits", "nuisanceBits"),
            ("defer", "nuisanceDefer"),
        ):
            args = toy()
            for arm in ("internal", "folded", "restored"):
                if field == "action":
                    acts = args[2]["992502"]
                    acts[arm] = flip(acts[arm], 42)
                else:
                    record = args[3]["992502"][arm]
                    record[field] = flip(record[field], 42)
            result = quay.grade(*args)
            self.assertTrue(result["seeds"]["992501"]["mechanism"])
            self.assertFalse(result["mechanism"])
            self.assertFalse(result["seeds"]["992502"]["criteria"][key])

    def test_explicit_gate_excludes_ambiguous(self):
        args = toy()
        acts = args[2]["992501"]
        bits = "".join(
            str(1 - int(b)) if i % 14 >= 12 else b
            for i, b in enumerate(acts["internal"])
        )
        acts["internal"] = acts["restored"] = acts["folded"] = bits
        self.assertTrue(quay.grade(*args)["mechanism"])
        acts["internal"] = acts["restored"] = acts["folded"] = acts["fixed"]
        self.assertFalse(quay.grade(*args)["seeds"]["992501"]["criteria"]["explicit"])

    def test_private_flags_and_exact_controls(self):
        for name in ("foldExact", "generalIdentity", "restored", "withdrawn"):
            args = toy()
            args[4]["992502"][name] = False
            self.assertFalse(quay.grade(*args)["mechanism"])
        for arm in ("restored", "withdrawn", "erased", "folded"):
            args = toy()
            acts = args[2]["992502"]
            acts[arm] = flip(acts[arm], 2)
            self.assertFalse(quay.grade(*args)["mechanism"])
            args = toy()
            pred = args[3]["992501"][arm]
            pred["defer"] = flip(pred["defer"], 2)
            self.assertFalse(quay.grade(*args)["mechanism"])
            if arm != "folded":
                args = toy()
                args[4]["992501"]["brier"][arm] = 0.124
                self.assertFalse(quay.grade(*args)["mechanism"])
        args = toy()
        args[4]["992501"]["brier"]["fixed"] = 0.12499999
        self.assertFalse(quay.grade(*args)["mechanism"])

    def test_reject_malformed_records(self):
        for idx, field, value in (
            (0, "links", [[1, 0], [0, 1], [0, True]]),
            (0, "links", [[1, 1], [1, 0]]),
            (0, "requests", [0, 1]),
            (1, "orientation", False),
            (1, "ambiguous", 2),
            (1, "outcomes", [1, None]),
        ):
            args = toy()
            args[idx][0][field] = value
            with self.assertRaises(ValueError):
                quay.grade(*args)
        for score in (True, float("nan"), 0.01):
            args = toy()
            args[4]["992501"]["brier"]["internal"] = score
            with self.assertRaises(ValueError):
                quay.grade(*args)
        for bits in ("0" * 111, "1" * 112, "z" * 112):
            args = toy()
            args[2]["992502"]["fixed"] = bits
            with self.assertRaises(ValueError):
                quay.grade(*args)
        args = toy()
        del args[4]["992502"]["foldExact"]
        with self.assertRaises(ValueError):
            quay.grade(*args)
