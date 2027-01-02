"""Hand-calculated conditional examples for SILVERBILL."""

import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_silverbill as s


class SilverbillTests(unittest.TestCase):
    def test_inactive_command(self):
        x = s.commands((1, -1), 0, 1, F(2), s.W)
        self.assertEqual(x, ((F(7, 5), 0), (F(-7, 5), 0)))

    def test_positive_ignores_other_axis(self):
        x = s.commands((1, 1), 1, 1, F(1), s.W)
        y = s.commands((1, 1), 1, 1, F(1), s.negate(s.W))
        self.assertEqual(x[0], (2, F(4, 5)))
        self.assertEqual(x, y)

    def test_precision_and_log_odds(self):
        self.assertEqual(s.precision((1, 0)), (F(12, 11), F(-4, 11)))
        direction = s.discriminator(((1, 0), (0, 1)))
        self.assertEqual(s.score(direction, ((0, 1), (1, 0))), F(-16, 11))
