"""Hand examples for ALIDADE, independent of the full comparison."""

import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_alidade as a


class AlidadeTests(unittest.TestCase):
    def test_one_tool_state_law(self):
        self.assertEqual(
            a.event_law("FZ", 1, 0), tuple(F(n, 64) for n in (49, 7, 1, 7))
        )
        self.assertEqual(a.event_law("E", 1, 1), (F(1, 8), F(7, 8)))

    def test_center_polarity_at_extremes(self):
        plus = {(p, h): w for p, h, w in a.tool_prior(1)}
        minus = {(p, h): w for p, h, w in a.tool_prior(-1)}
        self.assertEqual(plus[4, 1], 0)
        self.assertEqual(minus[4, 1], F(1, 3))

    def test_fresh_resamples_p(self):
        # P(11) = E[p^2] on one tool and E[p]^2 on separate tools.
        self.assertEqual(a.joint_law(("F", "F"), 0)[3], F(11, 32))
        self.assertEqual(a.joint_law(("F", "F"), 0, fresh=True)[3], F(1, 4))

    def test_verified_pair_shares_the_event(self):
        # Marginalizing the second event's F retains Z2. Each extreme p
        # contributes (3/4)^2 * (3/8) / 3 to the odd-parity contrast.
        law = a.joint_law(("FZ", "FZ"), 1)
        self.assertEqual(a.parity_signal(law, 0b1001), F(9, 64))

    def test_three_distinct_events(self):
        law = a.joint_law(("F", "F", "E"), -1)
        self.assertEqual(a.parity_signal(law, 0b111), F(-9, 64))

    def test_half_l1_distance(self):
        self.assertEqual(
            a.total_variation((F(1, 4), F(3, 4)), (F(2, 3), F(1, 3))), F(5, 12)
        )


if __name__ == "__main__":
    unittest.main()
