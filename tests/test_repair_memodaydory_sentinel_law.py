"""Small generic moment fixtures independent of the study rows."""

import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_sentinel_law as law


class SentinelLawTests(unittest.TestCase):
    def test_invalid_inputs(self):
        for panel, r in (
            ("bad", F(0)),
            ([], F(1)),
            ("shared", 0.5),
            ("competing", True),
            ("competing", F(5, 4)),
            ("shared", F(-1, 3)),
        ):
            with self.assertRaises(ValueError):
                law.exact(panel, r)

    def test_mass_at_endpoints(self):
        for p in (F(0), F(1)):
            masses = [law._mass(3, k, p) for k in range(4)]
            self.assertEqual(sum(masses), 1)
            self.assertEqual(masses[int(3 * p)], 1)

    def test_inclusive_null_tail(self):
        for null, expected in ((F(1, 20), F(1, 2)), (F(1, 19), F(0))):
            (one, positive), (zero, negative) = law._draws(1, null, F(1, 3), F(1, 2))
            self.assertEqual(one + zero, 1)
            self.assertEqual(positive["estimate"], 1)
            self.assertEqual(negative["estimate"], 0)
            self.assertEqual(positive["cautious"], expected)
            self.assertEqual(negative["cautious"], 0)

    def test_interior_estimate(self):
        # Two flips, P(agree)=1/2. At K=1 the unsaturated trust is 1/2.
        draws = list(law._draws(2, F(1, 4), F(1, 2), F(1, 2)))
        self.assertEqual([m for m, _ in draws], [F(1, 4), F(1, 2), F(1, 4)])
        self.assertEqual([u["estimate"] for _, u in draws], [1, F(1, 2), 0])

    def test_direct_joint_risk(self):
        # Generic population, two calibration samples. Compare the covariance
        # shortcut with the four possible joint sentinel and target outcomes.
        mu, v, r = F(2, 5), F(1, 10), F(3, 7)
        actual = law._reference(mu, v, r, 2)
        p11 = mu * mu + r * v
        cells = {
            (1, 1): p11,
            (1, 0): mu - p11,
            (0, 1): mu - p11,
            (0, 0): 1 - 2 * mu + p11,
        }
        self.assertEqual(actual["train"], p11 + cells[0, 0])
        self.assertEqual(actual["hitPass"], p11 / mu)
        self.assertEqual(actual["hitFail"], cells[0, 1] / (1 - mu))
        self.assertEqual(actual["gain"], v * v / (mu * (1 - mu)))
        for name, u in (("base", F(0)), ("oracle", r), ("full", F(1))):
            loss = hits = abstain = F(0)
            for (e, y), mass in cells.items():
                q = mu + u * (v / mu if e else -v / (1 - mu))
                loss += mass * (q - y) ** 2
                if q == F(1, 2):
                    abstain += mass
                    hits += mass / 2
                else:
                    hits += mass * int((q > F(1, 2)) == y)
            score = actual["policies"][name]
            self.assertEqual(
                score,
                {"forced": hits, "abstain": abstain, "brier": loss, "meanTrust": u},
            )
        for stats in actual["policies"].values():
            self.assertTrue(all(type(z) is F for z in stats.values()))

    def test_partial_abstention(self):
        # A positive sentinel puts the full model exactly at 1/2.
        ans = law._reference(F(1, 3), F(1, 18), F(0), 3)
        scores = ans["policies"]
        self.assertEqual(scores["full"]["abstain"], F(1, 3))
        self.assertEqual(scores["full"]["forced"], F(1, 3) * F(1, 2) + F(2, 3) ** 2)
        self.assertEqual(scores["full"]["brier"] - scores["base"]["brier"], ans["gain"])
        self.assertEqual(scores["base"], scores["oracle"])

    def test_averaging_over_independent_calibration(self):
        mu, v, r = F(1, 2), F(1, 16), F(1, 3)
        ans = law._reference(mu, v, r, 1)
        p = ans["train"]
        scores = ans["policies"]
        for metric, value in scores["estimate"].items():
            self.assertEqual(
                value, p * scores["full"][metric] + (1 - p) * scores["base"][metric]
            )
        self.assertEqual(scores["base"]["forced"], F(1, 2))
        self.assertEqual(scores["base"]["abstain"], 1)
        self.assertEqual(scores["cautious"], scores["base"])
