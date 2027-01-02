"""A hand-authored training example and one validation example."""

import unittest
from fractions import Fraction as F
from unittest.mock import patch

import rtm_repair_memodaydory_ferry_law as law


def _pair(u, e):
    return [[u, 0, 1], [u, 1, 1 ^ e]]


def _history(a, b):
    return {
        "old": [
            [_pair(k * 5 + i, int(i < c)) for i in range(5)]
            for k, c in enumerate((a, b))
        ],
        "requests": [1, 0, 1, 0, 1, 0],
        "anchor": [99, 0, 0],
        "binding": [1, 1],
    }


class LawTests(unittest.TestCase):
    def setUp(self):
        self.history = {"train": [_history(0, 4)], "validation": [_history(1, 2)]}
        self.history["train"][0]["anchor"][2] = 1
        self.train = [{"outcomes": [1, 0], "ambiguous": 0}]
        self.targets = [{"outcomes": [0, 1], "ambiguous": 1}]
        self.branches = [[_pair(10, 0), _pair(11, 1)]]
        self.probes = [{"0": _pair(10, 0), "1": _pair(11, 1)}]
        zero = "0" * 24
        upper = "001100" * 2 + "110000" * 2
        self.choices = {
            s: {"internal": zero, "uniform": zero, "withdrawn": zero, "upper": upper}
            for s in law._SEEDS
        }
        self.predictions = {
            s: {
                arm: {"bits": bits, "defer": "1" * 24}
                for arm, bits in {
                    "uniform": zero,
                    "withdrawn": zero,
                    "upper": upper,
                    "upperAtInternal": zero,
                    "before": "1" * 24,
                    "internal": zero,
                }.items()
            }
            for s in law._SEEDS
        }

    def run_audit(self):
        with patch.object(law, "_WORLDS", 1):
            result = law.audit(
                self.history,
                self.branches,
                self.train,
                self.probes,
                self.targets,
                self.choices,
                self.predictions,
            )
        return result["992401"]

    def test_pooled_training(self):
        m, e = law._fit(self.history["train"], self.branches, self.train)
        self.assertEqual((m[0], m[4], m[3], e), (F(1, 3), F(2, 3), F(1, 2), F(1, 4)))
        self.history["train"][0] = _history(0, 0)
        m, e = law._fit(self.history["train"], self.branches, self.train)
        self.assertEqual(m[0], F(1, 2))
        self.assertEqual(e, F(3, 4))

    def test_exact_decisions(self):
        row = self.run_audit()
        self.assertEqual(row["gainTies"], {"uniform": 24, "upper": 8})
        self.assertEqual(row["brier"]["uniform"], float(F(17, 64)))
        self.assertEqual(row["brier"]["withdrawn"], row["brier"]["uniform"])
        self.assertEqual(
            row["brier"]["upper"], float(F(2, 3) * F(1, 16) + F(1, 3) * F(17, 64))
        )
        self.assertEqual(
            row["internalVsBefore"]["matchesOldMajority"]["wrongToCorrect"], 12
        )
        self.assertEqual(
            row["internalVsBefore"]["opposesOldMajority"]["correctToWrong"], 12
        )

    def test_mapping_and_frequencies(self):
        self.history["validation"][0]["requests"] = [1] * 6
        self.history["validation"][0]["binding"] = [0, 1]
        rows = list(
            law._rows(
                self.history["validation"],
                self.probes,
                self.targets,
                [F(1, 2)] * 6,
                F(1, 4),
            )
        )
        self.assertEqual(rows[4][0]["upper"], (0, False, (F(9, 32), F(17, 32))))
        self.assertEqual(rows[16][0]["upper"], (1, False, (F(15, 32), F(23, 32))))

    def test_published_errors(self):
        for arm in law._LAWS:
            record = self.predictions["992402"][arm]
            record["defer"] = "0" * 24
            with self.assertRaises(ValueError):
                self.run_audit()
            record["defer"] = "1" * 24
        for arm in ("uniform", "upper", "withdrawn"):
            saved = self.choices["992401"][arm]
            self.choices["992401"][arm] = "1" * 24
            with self.assertRaises(ValueError):
                self.run_audit()
            self.choices["992401"][arm] = saved

    def test_phase_guards(self):
        self.probes[0]["0"][1][0] = 99
        with self.assertRaises(ValueError):
            self.run_audit()
