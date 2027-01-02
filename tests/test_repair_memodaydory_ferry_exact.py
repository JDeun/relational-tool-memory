"""Hand-calculated one-probe examples for FERRY."""

import unittest
from fractions import Fraction as F

from rtm_repair_memodaydory_ferry_exact import enumerate_scores

HALF = F(1, 2)
ERROR = F(1, 5)
FAIR = (HALF, HALF)


class TestFerryExact(unittest.TestCase):
    def test_known_request_and_wrong_probe(self):
        for k in (0, 1):
            hit = enumerate_scores(FAIR, F(k), k, F(k), FAIR, ERROR, 0)
            miss = enumerate_scores(FAIR, F(k), 1 - k, F(k), FAIR, ERROR, 0)
            self.assertEqual(hit, {"brier": F(4, 25), "accuracy": F(4, 5)})
            self.assertEqual(miss, {"brier": F(1, 4), "accuracy": HALF})
            for value in (*hit.values(), *miss.values()):
                self.assertIs(type(value), F)

    def test_uncertain_request(self):
        # Half of the requests refer to the other fair, unobserved lane.
        # The posterior probabilities are therefore 7/20 and 13/20.
        got = enumerate_scores(FAIR, HALF, 0, HALF, FAIR, ERROR, 1)
        self.assertEqual(got, {"brier": F(91, 400), "accuracy": F(13, 20)})

    def test_biased_probe_posterior(self):
        # The two probe results have probabilities 7/20 and 13/20.
        # Their conditional target probabilities are 4/7 and 1/13.
        m = (F(1, 4), F(1))
        got = enumerate_scores(m, F(0), 0, F(0), m, ERROR, 0)
        self.assertEqual(got, {"brier": F(12, 91), "accuracy": F(4, 5)})

    def test_anchor_before_tie_break(self):
        # A forecast of 1/2 predicts zero in both anchor conditions.
        m = (F(0), F(3, 4))
        for anchor, accuracy in ((0, F(1, 4)), (1, F(3, 4))):
            got = enumerate_scores(m, F(1), 0, F(1), FAIR, ERROR, anchor)
            self.assertEqual(got, {"brier": F(1, 4), "accuracy": accuracy})

    def test_misspecified_law(self):
        # The action cannot alter known effects. A mistaken mixing weight
        # forecasts 1/3 although the target probability is 1/4.
        m = (F(1), F(0))
        got = enumerate_scores(m, F(3, 4), 1, F(2, 3), m, ERROR, 0)
        self.assertEqual(got, {"brier": F(7, 36), "accuracy": F(3, 4)})
        # Incorrectly assuming a noiseless probe makes every miss cost one.
        got = enumerate_scores(FAIR, F(1), 1, F(1), FAIR, F(0), 0)
        self.assertEqual(got, {"brier": F(1, 5), "accuracy": F(4, 5)})

    def test_misspecified_effect_estimate(self):
        # Ignoring the probe and forecasting 1/4 on a fair target costs 5/16.
        got = enumerate_scores(FAIR, F(1), 0, F(1), (HALF, F(1, 4)), ERROR, 0)
        self.assertEqual(got, {"brier": F(5, 16), "accuracy": HALF})

    def test_invalid_and_impossible_estimates(self):
        args = [FAIR, HALF, 0, HALF, FAIR, ERROR, 0]
        for i, v in (
            (0, (HALF,)),
            (1, 0.5),
            (2, 2),
            (3, F(-1)),
            (4, (HALF, F(2))),
            (5, F(3, 2)),
            (6, True),
        ):
            bad = args.copy()
            bad[i] = v
            with self.subTest(i=i, v=v), self.assertRaises(ValueError):
                enumerate_scores(*bad)
        with self.assertRaisesRegex(ValueError, "zero estimated likelihood"):
            enumerate_scores(FAIR, HALF, 0, HALF, (F(0), HALF), F(0), 1)
