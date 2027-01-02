import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_gimbal as g


class TestGimbal(unittest.TestCase):
    def test_shared_polarity(self):
        # a=1/8, h=1/4. Two independent tools would give P(11)=(5/16)^2.
        single, paired = g.kernel(1, 1)
        self.assertEqual(single, (22, 10))
        self.assertEqual(paired, (148, 56, 52))
        self.assertEqual(Q(2 * paired[2] + paired[1], 512), Q(5, 16))

    def test_histogram_multiplicity(self):
        # Two placements for the single 1 and two for the mixed pair.
        hist = dict(g.histograms(2, 2))
        self.assertEqual(len(hist), 3 * 6)
        i = g.STATES.index((1, 1))
        self.assertEqual(hist[1, 1, 1][i], 2 * 22 * 10 * 2 * 56 * 52)

    def test_pair_posterior(self):
        # E[P(11)] = 31/96 and E[h P(11)] = 43/192.
        hist = dict(g.histograms(0, 1))
        self.assertEqual(g.posterior(hist[0, 0, 1]), Q(43, 62))
        self.assertEqual(g.posterior(hist[0, 0, 0]), Q(19, 62))
        self.assertEqual(g.posterior(hist[0, 1, 0]), Q(1, 2))

    def test_one_check_risk(self):
        # Estimates are 3/8 and 5/8. At h=1/4 the risk is 3/64 + a/16.
        row = g.design(1, 0)
        self.assertEqual(row["risk"][g.STATES.index((1, 0))], Q(11, 64))
        self.assertEqual(row["mean"], Q(7, 64))
        self.assertEqual(row["half"], Q(1, 64))
        self.assertEqual(row["vsIgnore"], {"lower": 8, "equal": 2, "higher": 5})

    def test_no_checks(self):
        row = g.design(0, 0)
        self.assertEqual(row["mean"], Q(1, 8))
        self.assertEqual(row["half"], 0)
        self.assertEqual(row["vsIgnore"]["equal"], 15)

    def test_optimum_requires_strict_gain(self):
        def toy(budget, pairs, mean):
            return {
                "budget": budget,
                "singles": budget - 2 * pairs,
                "pairs": pairs,
                "mean": mean,
            }

        rows = [toy(4, i, Q(1, 8)) for i in range(3)]
        self.assertEqual(g.optima(rows)["bestPairs"], [0, 1, 2])
        self.assertFalse(g.optima(rows)["mixedBeatsPure"])
        rows[1]["mean"] -= Q(1, 10**30)
        self.assertTrue(g.optima(rows)["mixedBeatsPure"])
        self.assertEqual(g.optima(rows)["bestPurePairs"], [0, 2])
        pure = [toy(2, i, Q(1, 8)) for i in range(2)]
        self.assertIsNone(g.optima(pure)["mixedBeatsPure"])


if __name__ == "__main__":
    unittest.main()
