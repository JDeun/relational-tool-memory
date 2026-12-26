import unittest
from fractions import Fraction
from unittest.mock import Mock, call

import rtm_repair_memodaydory_peach as peach


class PeachTest(unittest.TestCase):
    def test_retained_device_gets_fresh_noise(self):
        rng = Mock()
        rng.choice.return_value = (0, 0, 1)
        rng.randrange.side_effect = [2, 26, 27]
        self.assertEqual(peach.pair(rng, Fraction(3, 4)), (1, -1))
        rng.choice.assert_called_once_with(peach.a.HYPS)
        self.assertEqual(rng.randrange.call_args_list, [call(4), call(32), call(32)])

    def test_reselection_can_draw_original_device(self):
        rng = Mock()
        rng.choice.return_value = (1, 1, 0)
        rng.randrange.side_effect = [2, 7, 6]
        self.assertEqual(peach.pair(rng, Fraction(1, 2)), (-1, 1))
        self.assertEqual(rng.choice.call_args_list, [call(peach.a.HYPS)] * 2)

    def test_clipping_uses_registered_scale(self):
        self.assertEqual(peach.estimate([(1, 1)]), (Fraction(225, 122), 1))
        self.assertEqual(peach.estimate([(-1, 1)]), (Fraction(-255, 122), 0))

    def test_average_before_clipping(self):
        rows = [(-1, -1), (1, -1)]
        expected = Fraction(4 * (17**2 - 15 * 17), 2 * 488)
        self.assertEqual(peach.estimate(rows), (expected, expected))

    def test_design_mean_and_variance(self):
        means = [
            Fraction(peach.a.response(h, peach.CONTROL) - 16, 16) for h in peach.a.HYPS
        ]
        self.assertEqual(sum(means) / 8, peach.MEAN)
        self.assertEqual(
            sum((v - peach.MEAN) ** 2 for v in means) / 8, peach.REGISTERED_SCALE
        )
