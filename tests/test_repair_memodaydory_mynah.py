"""Hand checks for finite inclusion weighting and exact tie handling."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_mynah as m
import rtm_repair_memodaydory_spinebill as s


class LoggingTests(unittest.TestCase):
    def test_two_visible_events(self):
        weights = {(a, b): w for a, b, w in m.multinomial(2, 144, 7)}
        self.assertEqual(weights[0, 0], 105**2)
        self.assertEqual(weights[1, 1], 2 * 144 * 7)
        self.assertEqual(sum(weights.values()), 256**2)

    def test_one_smoothed_event(self):
        # Given true oriented mean 1/8, one random-only estimate
        # is +1/3, -1/3 or zero with weights 9, 7 and 240.
        error = (
            9 * (Q(1, 3) - Q(1, 8)) ** 2
            + 7 * (Q(1, 3) + Q(1, 8)) ** 2
            + 240 * Q(1, 8) ** 2
        ) / 256
        self.assertAlmostEqual(m.conditional(1, 1)["random"]["prior_mse"], float(error))

    def test_response_against_spinebill(self):
        # (40,6) gives mean 17/24, an exact buy/stop tie for u=-v=3/4.
        for t, a, b in ((1, 0, 0), (-3, 40, 6), (5, 2, 16)):
            base, slope, paid = m.response(a, b)
            for sign in (-1, 1):
                hit, buy, _, _ = s.conditional(
                    Q(t * sign, 8), Q((a - b) * sign, a + b + 2)
                )
                self.assertEqual(Q(base + t * slope, m.HIT_DEN), hit)
                self.assertEqual(Q(paid, len(m.OBS)), buy)
