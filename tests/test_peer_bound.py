"""Check enumerated peer costs against event-count and truncated-binomial laws."""

import json
import unittest
from math import comb, fsum

import rtm_peer_bound as bound


class PeerBoundTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = bound.report()

    def test_closed_form_per_unchecked_item(self):
        r = self.r
        self.assertEqual(json.loads(json.dumps(r, allow_nan=False)), r)
        self.assertEqual(r["statesPerOrientation"], 6561)
        self.assertEqual(r["qNumerators"], [1, 5, 9, 13])
        untested = 8 * 0.7 - (1 - 0.3**8)
        for i, q in enumerate(r["q"]):
            for key, prob in (
                ("unchecked", 1),
                ("first", 2 * q * (1 - q)),
                ("perfect", min(q, 1 - q)),
                ("ignore", 0.5),
            ):
                self.assertAlmostEqual(
                    r["perGroup"][key][i], untested * prob, places=13
                )

    def test_pooled_failures(self):
        # Size-biased identity: E[F 1{F>b}]=192 p P(Bin(191,p)>=b).
        def tail(n, k):
            return fsum(comb(n, i) * 0.7**i * 0.3 ** (n - i) for i in range(k, n + 1))

        for b in (40, 56, 68, 80):
            expected = 192 * 0.7 * tail(191, b) - b * tail(192, b + 1)
            self.assertAlmostEqual(self.r["deferred"][str(b)], expected, delta=3e-12)
            surplus = fsum(
                (b - i) * comb(192, i) * 0.7**i * 0.3 ** (192 - i) for i in range(b)
            )
            self.assertGreater(self.r["surplus"][str(b)], 0.0)
            self.assertAlmostEqual(self.r["surplus"][str(b)] / surplus, 1.0, places=12)

    def test_budget_and_opportunity_cost(self):
        r = self.r
        self.assertAlmostEqual(r["feePerTarget"], 0.0725)
        self.assertAlmostEqual(
            r["perfectSavingUpper"], (5.6 - 1 + 0.3**8) * 4 / 49 / 16
        )
        for key in ("first56", "strong68", "none80"):
            self.assertAlmostEqual(
                r["reallocationSaving"][key], r["cost"]["first40"] - r["cost"][key]
            )
            self.assertAlmostEqual(
                r["perfectMinusReallocation"][key],
                r["cost"]["perfect40"] - r["cost"][key],
            )
        self.assertAlmostEqual(r["reallocationSaving"]["first56"], 16 * 0.65 / 384)
        self.assertGreater(r["cost"]["perfect40"], r["cost"]["first56"])
        self.assertAlmostEqual(
            r["cost"]["none80"], 0.0725 + 0.15 + 0.65 * r["deferred"]["80"] / 384
        )
        self.assertAlmostEqual(
            r["cost"]["strong68"],
            0.0725
            + 0.075
            + (0.65 * r["deferred"]["68"] + 12 * (4.6 + 0.3**8) * 13 / 98) / 384,
        )
        self.assertAlmostEqual(
            r["firstVsIgnoreSaving"], r["cost"]["ignore40"] - r["cost"]["first40"]
        )
