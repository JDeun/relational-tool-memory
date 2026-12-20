import json
import unittest
from fractions import Fraction as F
from itertools import product
from math import comb

from research.evaluations import (
    rtm_carry_online_budget_confirmation_reliability_reference as ref,
)


class ReliabilityReference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc = json.loads(json.dumps(ref.report(), allow_nan=False))

    def test_empty_history_and_oracle(self):
        self.assertTrue(self.doc["pass"])
        self.assertEqual(self.doc["maxError"], 0)
        self.assertEqual(self.doc["stable"]["0"], self.doc["switch"]["0"])
        empty = self.doc["stable"]["0"]
        scores = empty["exact"]["risk"]
        self.assertEqual(F(scores["first"]), F(4, 25))
        for policy in ("unknown", "empirical", "ignoreSwitch", "bayes"):
            self.assertEqual(F(scores[policy]), F(84, 589))
            self.assertIsNone(empty["minFlip"][policy])
        self.assertEqual(F(scores["known"]), (F(4, 25) + F(36, 481)) / 2)
        conflict = empty["counts"][0]["rows"][1]["exact"]
        self.assertEqual(F(conflict["target"]), F(12, 19))
        self.assertEqual(F(conflict["known"]["reliable"]), F(4, 13))
        self.assertEqual(F(conflict["known"]["random"]), F(4, 5))

    def test_reconstruct_visible_risk_and_labels(self):
        for law in ("stable", "switch"):
            for length, result in self.doc[law].items():
                n = int(length)
                scores = {m: F(0) for m in result["risk"] if m != "known"}
                for k, group in enumerate(result["counts"]):
                    # Both type-specific counts are binomial. The current switch
                    # cannot alter the probability of historical success.
                    mass = comb(n, k) * (F(9**k, 10**n) + F(1, 2**n)) / 2
                    self.assertEqual(mass, F(group["exact"]["mass"]))
                    self.assertEqual(len(group["rows"]), 8)
                    positive = F(0)
                    for obs, row in zip(
                        product(range(2), repeat=3), group["rows"], strict=True
                    ):
                        self.assertEqual(obs, (row["e"], row["r"], row["q"]))
                        exact = row["exact"]
                        neg, pos = map(F, exact["labelMass"])
                        positive += pos
                        self.assertEqual(neg + pos, F(exact["mass"]))
                        self.assertEqual(neg + pos, F(exact["conditionalMass"]) * mass)
                        self.assertEqual(pos / (neg + pos), F(exact["target"]))
                        for m in scores:
                            p = F(exact["prediction"][m])
                            scores[m] += neg * p**2 + pos * (1 - p) ** 2
                    self.assertEqual(positive, mass / 2)
                for m, score in scores.items():
                    self.assertEqual(score, F(result["exact"]["risk"][m]))

    def test_conflict_threshold_and_ties(self):
        self.assertFalse(ref.flips(F(4, 5)))
        self.assertTrue(ref.flips(F(4, 5) + F(1, 10**30)))
        self.assertEqual(ref.posterior(0, 0, 1, F(4, 5)), F(1, 2))
        for n, expected in zip(ref.SIZES, [None, None, 2, 4, 7, 13], strict=True):
            stable = self.doc["stable"][str(n)]["minFlip"]
            changed = self.doc["switch"][str(n)]["minFlip"]
            self.assertEqual(stable["bayes"], expected)
            self.assertEqual(changed["ignoreSwitch"], expected)
            self.assertIsNone(changed["bayes"])
            self.assertEqual(changed["known"], {"random": None, "reliable": 0})

    def test_switch_shrinks_both_extremes(self):
        for n in ref.SIZES[1:]:
            result = self.doc["switch"][str(n)]
            self.assertLess(result["risk"]["bayes"], result["risk"]["ignoreSwitch"])
            for count in result["counts"]:
                a = count["exact"]["accuracy"]
                self.assertEqual(F(a["bayes"]), (F(a["ignoreSwitch"]) + F(7, 10)) / 2)
                self.assertLess(F(a["bayes"]), F(4, 5))
            self.assertGreater(result["counts"][0]["accuracy"]["bayes"], 0.5)
            self.assertEqual(result["counts"][0]["accuracy"]["empirical"], 0)
            self.assertEqual(result["counts"][-1]["accuracy"]["empirical"], 1)

    def test_lucky_random_history_and_risk_bounds(self):
        for law in ("stable", "switch"):
            previous = F(1)
            for n in ref.SIZES:
                result = self.doc[law][str(n)]
                risk = result["exact"]["risk"]
                self.assertLessEqual(F(risk["known"]), F(risk["bayes"]))
                self.assertLessEqual(F(risk["bayes"]), previous)
                previous = F(risk["bayes"])
                if n:
                    special = result["exact"]["randomAllSuccess"]
                    self.assertEqual(F(special["empiricalExcessOverFirst"]), F(17, 50))
                    if law == "stable":
                        self.assertEqual(
                            F(special["probabilityGivenRandom"]), F(1, 2**n)
                        )
        # Switching can turn a previously reliable source into a random one.
        lucky = self.doc["switch"]["16"]["exact"]["randomAllSuccess"]
        self.assertEqual(
            F(lucky["probabilityGivenRandom"]), (3 * F(1, 2**16) + F(9, 10) ** 16) / 4
        )


if __name__ == "__main__":
    unittest.main()
