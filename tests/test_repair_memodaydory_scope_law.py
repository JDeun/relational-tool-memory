"""One invented archive, independent of the device and recorded panels."""

import unittest
from fractions import Fraction
from unittest.mock import patch

import rtm_repair_memodaydory_scope_law as law


def _toy_pair(u, effect):
    return [[u, 0, 1], [u, 1, 1 ^ effect]]


class LawTests(unittest.TestCase):
    def setUp(self):
        self.history = [
            {
                "old": [
                    [_toy_pair(u, 0) for u in range(5)],
                    [_toy_pair(u, 1) for u in range(5, 10)],
                ],
                "anchor": [99, 0, 0],
            }
        ]
        self.observations = [{"0": _toy_pair(10, 1), "1": _toy_pair(11, 0)}]
        self.targets = [[0, 0]]
        self.choices = {
            s: {"uniform": "0" * 12, "upper": "0011" * 3, "internal": "0" * 12}
            for s in law._SEEDS
        }
        self.pred = {
            s: {
                arm: {
                    "bits": bits * 3,
                    "defer": ("1100" if arm == "upperAtInternal" else "1111") * 3,
                }
                for arm, bits in {
                    "uniform": "1111",
                    "upper": "0011",
                    "upperAtInternal": "0011",
                    "before": "1100",
                    "internal": "0011",
                    "direct": "0000",
                }.items()
            }
            for s in law._SEEDS
        }

    def run_audit(self):
        with patch.object(law, "_WORLDS", 1):
            result = law.audit(
                self.history, self.observations, self.choices, self.pred, self.targets
            )
            return result["992301"]

    def test_closed_form(self):
        row = self.run_audit()
        self.assertEqual(row["uniformGainTies"], 12)
        self.assertEqual(
            row["brier"],
            {
                "uniform": float(Fraction(22, 35) ** 2),
                "upper": float(Fraction(13, 50)),
                "upperAtInternal": float(
                    (Fraction(2, 5) ** 2 + Fraction(6, 7) ** 2) / 2
                ),
            },
        )
        diag = row["vsInternalBefore"]
        self.assertEqual(diag["internal"]["matchesOldMajority"]["wrongToCorrect"], 6)
        self.assertEqual(diag["internal"]["opposesOldMajority"]["correctToWrong"], 6)
        self.assertEqual(diag["direct"]["all"]["correctAfter"], 12)
        self.assertEqual(diag["upper"]["all"]["correctBefore"], 6)

    def test_baseline_flip_preserves_effect_strata(self):
        first = self.run_audit()
        self.history[0]["anchor"][2] = 1
        self.targets = [[1, 1]]
        for seed in self.pred.values():
            for record in seed.values():
                record["bits"] = record["bits"].translate(str.maketrans("01", "10"))
        self.assertEqual(first, self.run_audit())

    def test_boundaries(self):
        for p, expected in (
            (Fraction(1, 4), ("0", "1")),
            (Fraction(1, 2), ("0", "1")),
            (Fraction(3, 4), ("1", "1")),
        ):
            self.assertEqual(law._decision(p), expected)
        prior = (Fraction(1, 7), Fraction(3, 7))
        self.assertEqual(law._choice(prior, Fraction(1, 2)), (1, False))

    def test_reject_wrong_calls(self):
        for name in ("upper", "uniform"):
            saved = self.choices["992302"][name]
            self.choices["992302"][name] = "1" * 12
            with self.assertRaises(ValueError):
                self.run_audit()
            self.choices["992302"][name] = saved
        for name in ("upper", "uniform", "upperAtInternal"):
            for field in ("bits", "defer"):
                saved = self.pred["992302"][name][field]
                self.pred["992302"][name][field] = "0" * 12
                with self.assertRaises(ValueError):
                    self.run_audit()
                self.pred["992302"][name][field] = saved

    def test_reject_wrong_observation_or_target(self):
        self.observations[0]["1"][1][0] = 99
        with self.assertRaises(ValueError):
            self.run_audit()
        self.observations[0]["1"][1][0] = 11
        self.targets[0][1] = False
        with self.assertRaises(ValueError):
            self.run_audit()
