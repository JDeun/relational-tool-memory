"""Hand-written COVE fixture with four worlds, unrelated to the experiment."""

import unittest
from unittest.mock import patch

import rtm_repair_memodaydory_cove_grade as grade


def _invert(bits):
    return bits.translate(str.maketrans("01", "10"))


def _flip(bits, indices):
    result = list(bits)
    for i in indices:
        result[i] = _invert(result[i])
    return "".join(result)


def _old():
    # Majority paired effect is zero despite a majority of positive final bits.
    return [[1, 1], [0, 0], [0, 1]]


class CoveGrade(unittest.TestCase):
    def setUp(self):
        # First two worlds agree on targets because W and both effects swap.
        # In the last two worlds the two effects agree.
        self.targets = [[0, 1, 0, 0], [1, 0, 1, 0], [0, 0, 1, 0], [1, 1, 0, 1]]
        self.history = [
            [_old(), _old(), _old(), _old(), i, [1, 1, 0]] for i in range(4)
        ]
        original = "010101" * 2
        reversed_alias = "100110" * 2
        base = original + reversed_alias
        other = reversed_alias + original
        roles = base * 6 + other * 2
        lanes = base + _invert(base)
        self.labels = lanes * 2 + "0" * 48 + "1" * 48
        n = len(self.labels)
        self.n = n
        self.actions = {}
        self.predictions = {}
        self.stats = {}
        for seed in grade.SEEDS:
            self.actions[seed] = {}
            self.predictions[seed] = {}
            self.stats[seed] = {"brier": {}, "mechanism": True, "private": [1, 2]}
            for arm in grade.ARMS:
                self.actions[seed][arm] = ("4" if arm == "skip" else "0") * n
                self.predictions[seed][arm] = {
                    "bits": self.labels,
                    "prior": self.labels if arm == "skip" else _invert(self.labels),
                    "role": _flip(roles, [0, 4])
                    if arm in ("direct", "constant")
                    else roles,
                    "lane": lanes + _invert(lanes) * 2 + other + _invert(other),
                    "defer": "0" * n,
                }
                indices = (
                    [0, 48, 96, 144]
                    if arm in grade.CONTROLS and arm != "folded"
                    else []
                )
                self.errors(seed, arm, indices)

    def errors(self, seed, arm, indices):
        self.predictions[seed][arm]["bits"] = _flip(self.labels, indices)
        self.stats[seed]["brier"][arm] = len(indices) / self.n

    def run_grade(self):
        with (
            patch.object(grade, "_TOOLS", ("8", "9")),
            patch.object(grade, "_WORLDS_PER_TOOL", 2),
        ):
            return grade.grade(
                self.targets, self.history, self.actions, self.predictions, self.stats
            )

    def test_public_shape(self):
        report = self.run_grade()
        self.assertEqual((report["rows"], report["worlds"]), (192, 4))
        self.assertTrue(report["mechanism"])
        self.assertTrue(report["earlyCueAdvantage"])
        self.assertFalse(report["strictAccuracy"])

        def walk(cell):
            if type(cell) is dict:
                for key, value in cell.items():
                    self.assertIs(type(key), str)
                    self.assertNotIn(
                        key, ("private", "targets", "history", "byWorld", "byPrompt")
                    )
                    walk(value)
            else:
                self.assertIn(type(cell), (bool, int, float, type(None)))

        walk(report)

    def test_groups_and_actions(self):
        table = self.run_grade()["seeds"]["993101"]["scores"]
        arm = table["internal"]
        for k in (
            "correct",
            "roleCorrect",
            "laneCorrect",
            "wrongToCorrect",
            "nondeferred",
        ):
            self.assertEqual(arm[k], 192)
        self.assertEqual(arm["priorCorrect"], 0)
        self.assertEqual(arm["correctToWrong"], 0)
        self.assertEqual(arm["actions"]["effect0"], 192)
        self.assertEqual(table["skip"]["actions"]["skip"], 192)
        self.assertEqual(arm["byForm"]["explicit"]["correct"], 64)
        self.assertEqual(arm["byTool"]["8"]["correct"], 96)
        self.assertEqual(arm["byLanguage"]["ko"]["correct"], 96)
        self.assertEqual(arm["bySignal"]["3"]["correct"], 48)
        self.assertEqual(arm["byEffectMajority"]["match"]["total"], 96)
        self.assertEqual(arm["byWiringMajority"]["match"]["total"], 96)
        self.assertEqual(arm["byConventionMajority"]["match"]["total"], 144)
        for key, group in table["constant"].items():
            if key.startswith("by"):
                self.assertEqual(sum(x["correct"] for x in group.values()), 188)
                self.assertEqual(sum(x["fixedByInternal"] for x in group.values()), 4)

    def test_wiring_convention_and_both(self):
        pairs = self.run_grade()["seeds"]["993102"]["scores"]["internal"]["pairs"]
        for key, opposite, role_changes, lane_changes in (
            ("language", 0, 0, 0),
            ("wiring", 48, 0, 96),
            ("convention", 32, 64, 64),
            ("both", 16, 64, 32),
        ):
            with self.subTest(pair=key):
                pair = pairs[key]
                self.assertEqual(pair["pairs"], 96)
                self.assertEqual(pair["bothCorrect"], 96)
                self.assertEqual(pair["opposite"]["bothCorrect"], opposite)
                self.assertEqual(pair["same"]["bothCorrect"], 96 - opposite)
                self.assertEqual(pair["roleChanges"], role_changes)
                self.assertEqual(pair["laneChanges"], lane_changes)
                self.assertEqual(pair["flips"], opposite)

    def test_exclusion_and_exact_tie(self):
        row = self.run_grade()["seeds"]["993101"]
        self.assertFalse(row["accuracyByControl"]["folded"]["strict"])
        self.assertTrue(row["criteria"]["foldedDecisions"])
        self.assertEqual(
            row["accuracyByControl"]["direct"],
            {"strict": True, "internalGap": 4, "minWorldOutGap": 3, "minToolOutGap": 2},
        )
        for seed in grade.SEEDS:
            self.errors(seed, "folded", [0, 48, 96, 144])
        result = self.run_grade()
        # Scores can be higher while the exact-control check fails.
        self.assertFalse(result["mechanism"])
        self.assertTrue(result["strictAccuracy"])
        self.errors("993102", "plug", [0, 48])
        result = self.run_grade()
        self.assertFalse(result["strictAccuracy"])
        plug = result["seeds"]["993102"]["scores"]["plug"]
        self.assertEqual(
            (plug["internalGap"], plug["minWorldOutGap"], plug["minToolOutGap"]),
            (2, 1, 0),
        )

    def test_invariance_checks(self):
        seed = "993102"
        self.predictions[seed]["nuisance"]["lane"] = "0" * self.n
        self.actions[seed]["restored"] = "1" * self.n
        record = self.predictions[seed]["internal"]
        record["role"] = _flip(record["role"], [0])
        self.actions[seed]["folded"] = "4" * self.n
        report = self.run_grade()
        self.assertFalse(report["mechanism"])
        self.assertTrue(report["seeds"]["993101"]["mechanism"])
        flags = report["seeds"][seed]["criteria"]
        for key in ("wiringRoleStable", "nuisance", "restored", "foldedDecisions"):
            self.assertFalse(flags[key])

    def test_early_requires_both_forms_and_preservation(self):
        seed = "993101"
        for i in (0, 2, 4):
            # Each of the three forms can fail on its own.
            for arm in ("internal", "restored", "nuisance"):
                item = self.predictions[seed][arm]
                item["role"] = _flip(item["role"], [i, i + 24])
            report = self.run_grade()
            self.assertFalse(report["earlyCueAdvantage"])
            self.assertTrue(report["mechanism"])
            for arm in ("internal", "restored", "nuisance"):
                item = self.predictions[seed][arm]
                item["role"] = _flip(item["role"], [i, i + 24])

    def test_misses_and_deferrals(self):
        seed = "993101"
        self.errors(seed, "internal", [1, 49])
        self.predictions[seed]["internal"]["defer"] = "1" * self.n
        self.stats[seed]["brier"]["internal"] = 0.25
        table = self.run_grade()["seeds"][seed]["scores"]
        self.assertEqual(table["direct"]["fixedByInternal"], 4)
        self.assertEqual(table["direct"]["lostByInternal"], 2)
        self.assertEqual(table["direct"]["internalGap"], 2)
        self.assertIsNone(table["internal"]["nondeferredErrorRate"])
        self.assertEqual(
            table["internal"]["brierRange"],
            {
                "lower": (190 + 4 * 2) / (16 * 192),
                "upper": (4 * 190 + 9 * 2) / (16 * 192),
            },
        )
        self.stats[seed]["brier"]["internal"] = 0.0
        with self.assertRaisesRegex(ValueError, "Brier"):
            self.run_grade()

    def test_invalid_records(self):
        self.actions["993101"]["folded"] = "5" * self.n
        with self.assertRaises(ValueError):
            self.run_grade()
        self.actions["993101"]["folded"] = "0" * self.n
        self.predictions["993101"]["internal"]["role"] = "0"
        with self.assertRaises(ValueError):
            self.run_grade()
        self.predictions["993101"]["internal"]["role"] = "0" * self.n
        self.history[0][0][0][0] = True
        with self.assertRaises(ValueError):
            self.run_grade()
        self.history[0][0][0][0] = 1
        self.targets[0][0] = 2
        with self.assertRaises(ValueError):
            self.run_grade()

    def test_private_gate_and_brier(self):
        self.stats["993102"]["mechanism"] = False
        self.assertFalse(self.run_grade()["mechanism"])
        self.stats["993101"]["brier"]["internal"] = float("nan")
        with self.assertRaises(ValueError):
            self.run_grade()
