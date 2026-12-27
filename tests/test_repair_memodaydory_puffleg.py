"""Hand cases for PUFFLEG."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_puffleg as m


class TestPuffleg(unittest.TestCase):
    def test_prior_and_channel_predictions(self):
        self.assertEqual(m.belief(m.ZERO), (Q(9, 16), (Q(17, 32), Q(9, 16), Q(5, 8))))
        # K alone is independent of the target pair.
        self.assertEqual(m.belief((0, 0, -2))[0], Q(9, 16))
        self.assertEqual(m.fixed((0, 0, 2)), Q(9, 16))

    def test_stop_on_ties(self):
        for allow in (True, False):
            choose = m.solver((1, 1, 1), allow)
            for b in (0, 1):
                self.assertEqual(choose(b), m.Plan("stop", Q(9, 16), m.ZERO))
        self.assertLess(m.action_order((1, 0, 0)), m.action_order((1, 1, 0)))
        self.assertLess(m.action_order((2, 0, 0)), m.action_order((0, 1, 0)))

    def test_three_passive_observations(self):
        # Only three negative observations change the most likely pair.
        target = Q(9, 16) * (1 - Q(3, 8) ** 3) + Q(3, 16) * Q(5, 8) ** 3
        self.assertEqual(m.fixed((3, 0, 0)), target)
        pick = m.solver((1, 5, 5), True)(3)
        self.assertEqual((pick.first, pick.value), ("passive", target))
        # Stop at the first positive or after three. Pr(CE=+)=10/16.
        expected = sum(
            Q(10, 16) * Q(3, 8) ** k + Q(6, 16) * Q(5, 8) ** k for k in range(3)
        )
        self.assertEqual(pick.counts, (expected, 0, 0))

    def test_calibration_after_request(self):
        # Before learning K, observing EK=- once leaves the prior winner intact.
        score, prob = m.belief((0, -1, 0))
        self.assertEqual(score, Q(9, 16) * Q(3, 8) / Q(7, 16))
        self.assertEqual(prob[2], Q(1, 4) + Q(1, 2) * Q(9, 14))
