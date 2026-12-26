"""PARALLAX hand checks on isolated channels and single invented histories."""

import unittest
from fractions import Fraction as Q
from itertools import product

import rtm_repair_memodaydory_parallax as p


class ParallaxTest(unittest.TestCase):
    def test_shared_flip_and_independent_errors(self):
        for c in p.RATES:
            grouped = [0, 0, 0]
            for shared, a, b in product((0, 1), repeat=3):
                mass = (c if shared else 1 - c) * (1 if a else 7) * (1 if b else 7)
                grouped[(shared ^ a) if a == b else 2] += mass
            pair = ((1, 0), (0, 0))
            self.assertEqual([x[0] for x in p.outcomes(pair, 48 * c)], grouped)
            self.assertEqual(grouped[0] + grouped[1], 50)
            self.assertEqual(grouped[1] / 50, p.wrong(c))

    def test_random_selection_counts_agreements(self):
        self.assertEqual(
            p.agreements(2, "random"),
            {0: Q(49, 1024), 1: Q(350, 1024), 2: Q(625, 1024)},
        )
        self.assertEqual(p.agreements(2, "disagree"), {0: 1})
        self.assertEqual(p.agreements(2, "agree"), {2: 1})

    def test_posterior_after_one_agreement(self):
        for m, expected in enumerate((Q(3, 20), Q(27, 80))):
            probs = p.likelihood(1, m)
            posterior = sum(c * w for c, w in zip(p.RATES, probs, strict=True)) / sum(
                probs
            )
            self.assertEqual(posterior, expected)
        self.assertEqual(p.likelihood(0, 0), (1,) * 5)

    def test_decisions_when_sign_controls_target(self):
        choices = [p.options(((1, 1), (1, -1)))]
        buy = p.select(choices, 2, Q(0))
        cost = (1 + Q(25, 32)) / 128
        self.assertEqual(buy[0], (Q(7, 8), Q(25, 32), 1, Q(7, 8) - cost))
        self.assertEqual(buy[1], (Q(1, 2), Q(25, 32), 1, Q(1, 2) - cost))
        skip = p.select(choices, 2, Q(1, 2))
        self.assertEqual(skip, ((Q(1, 2), 0, 0, Q(1, 2)),) * 2)

    def test_no_pair_when_exactly_break_even(self):
        # 48 * 19/512 units of payoff offset 1 + 50/64 paid checks.
        choices = [p.options(((512, 19), (512, -19)))]
        self.assertEqual(p.select(choices, 1024, Q(0))[0][2], 0)
        self.assertEqual(p.recovery(1, Q(1, 256)), {"recover": 2, "profit": 3})
        self.assertIsNone(p.recovery(1, Q(0))["recover"])

    def test_quota_randomization_and_estimation(self):
        # The conditional prior mean is 3/16 and variance is 1/32.
        policy = [p.options(((18, 1), (18, -1)))]

        def freeze(c):
            return p.select(policy, 36, c)

        known = [p.realize(freeze(c), c)[-1] for c in p.RATES]
        calibrated = [p.calibrate(a, freeze) for a in (0, 1)]
        self.assertEqual(calibrated[0][0], Q(1, 32))
        a, r, d = [
            p.summarize(1, m, calibrated, known)
            for m in ("agree", "random", "disagree")
        ]
        self.assertLess(a["mse"], d["mse"])
        self.assertGreater(a["gain"], 0)
        self.assertLess(a["by_rate"][-1]["gain"], 0)
        self.assertEqual(d["gain"], 0)
        self.assertEqual(r["mse"], (25 * a["mse"] + 7 * d["mse"]) / 32)
        self.assertEqual(r["gain"], 25 * a["gain"] / 32)
