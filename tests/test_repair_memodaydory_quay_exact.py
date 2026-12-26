"""Hand-calculated QUAY examples, independent of experiment generation."""

import unittest
from fractions import Fraction as F

from rtm_repair_memodaydory_quay_exact import enumerate_scores

HALF = F(1, 2)
FAIR = (HALF, HALF)
KNOWN = (F(0), F(1))
NOISE = F(1, 5)


class QuayExact(unittest.TestCase):
    def test_link_histories(self):
        # Likelihood ratios of the two orientations are 1:27, 1:3, 3:1, 27:1.
        for count, theta in enumerate((F(1, 28), F(1, 4), F(3, 4), F(27, 28))):
            for role, lane in ((F(0), theta), (F(1), 1 - theta), (HALF, HALF)):
                result = enumerate_scores(KNOWN, count, role, 1, lane, KNOWN, NOISE, 0)
                self.assertEqual(result["actualLane"], lane)
                self.assertEqual(result["accuracy"], max(lane, 1 - lane))
                self.assertEqual(result["fitAccuracy"], result["accuracy"])
                self.assertEqual(result["brier"], lane * (1 - lane))
                self.assertTrue(all(type(x) is F for x in result.values()))

    def test_unknown_role(self):
        # A fair role neutralizes even unanimous links. The two fitted
        # conditional forecasts are 7/20 and 13/20 with equal probability.
        for k in (0, 1):
            result = enumerate_scores(FAIR, 3, HALF, k, HALF, FAIR, NOISE, 1)
            self.assertEqual(
                result,
                {
                    "actualLane": HALF,
                    "brier": F(91, 400),
                    "accuracy": F(13, 20),
                    "fitAccuracy": F(13, 20),
                },
            )

    def test_tie_with_biased_actual_target(self):
        # A forecast of 1/2 predicts zero even if the anchor changes.
        for anchor, expected in ((0, F(1, 4)), (1, F(3, 4))):
            got = enumerate_scores(KNOWN, 2, F(0), 0, HALF, KNOWN, NOISE, anchor)
            self.assertEqual(got["accuracy"], expected)
            self.assertEqual(got["fitAccuracy"], HALF)
            self.assertEqual(got["brier"], F(1, 4))

    def test_misplaced_confidence(self):
        # Assuming a noiseless observation and always requesting lane 1
        # gives perfect fitted accuracy. Its true accuracy is 3/4 * 4/5 + 1/4 * 1/2.
        got = enumerate_scores(FAIR, 2, F(0), 1, F(1), FAIR, F(0), 0)
        self.assertEqual(
            got,
            {
                "actualLane": F(3, 4),
                "accuracy": F(29, 40),
                "fitAccuracy": F(1),
                "brier": F(11, 40),
            },
        )
        other = enumerate_scores(FAIR, 2, F(0), 0, F(1), FAIR, F(0), 0)
        self.assertEqual(other["accuracy"], HALF)
        self.assertEqual(other["fitAccuracy"], HALF)
        self.assertEqual(other["brier"], F(1, 4))

    def test_biased_effect_and_ambiguous_role(self):
        # The lane 1 chance is 3/4. Probe 1 has positive mass 7/20 and
        # forecasts 3/7 on a positive, 3/52 on a negative.
        m = (F(0), F(1, 4))
        result = enumerate_scores(m, 2, F(0), 1, F(3, 4), m, NOISE, 0)
        self.assertEqual(result["accuracy"], F(13, 16))
        self.assertEqual(result["fitAccuracy"], F(13, 16))
        self.assertEqual(result["brier"], F(705, 5824))
        got = enumerate_scores(KNOWN, 1, F(3, 4), 0, F(1, 4), KNOWN, NOISE, 0)
        self.assertEqual(got["actualLane"], F(5, 8))
        self.assertEqual(got["accuracy"], F(3, 8))
        self.assertEqual(got["fitAccuracy"], F(3, 4))
        self.assertEqual(got["brier"], F(3, 8))

    def test_distinct_estimated_effects(self):
        # Fitted lane 1 is never observed and predicts 1/4. The actual
        # outcome is fair, so the error averages (1/16 + 9/16)/2.
        got = enumerate_scores(FAIR, 0, F(1), 0, F(1), (HALF, F(1, 4)), NOISE, 0)
        self.assertEqual(got["accuracy"], HALF)
        self.assertEqual(got["fitAccuracy"], F(3, 4))
        self.assertEqual(got["brier"], F(5, 16))

    def test_invalid_or_undefined(self):
        args = [FAIR, 1, HALF, 1, HALF, FAIR, NOISE, 0]
        for index, value in [
            (0, (HALF,)),
            (1, True),
            (1, F(1)),
            (1, -1),
            (1, 4),
            (2, 0.5),
            (3, False),
            (4, F(-1)),
            (5, (0, 2)),
            (6, F(3, 2)),
            (7, 2),
        ]:
            bad = args.copy()
            bad[index] = value
            with self.subTest(index=index, value=value), self.assertRaises(ValueError):
                enumerate_scores(*bad)
        with self.assertRaisesRegex(ValueError, "zero estimated likelihood"):
            enumerate_scores(FAIR, 2, HALF, 1, HALF, KNOWN, F(0), 1)
