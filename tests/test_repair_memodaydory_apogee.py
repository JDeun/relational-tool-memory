import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_apogee as a


def line(u, d):
    return (0, 0, 0, u, 0, 0, 0, d)


class ApogeeTests(unittest.TestCase):
    def test_unique_skip_at_tie(self):
        cuts = a.changes([line(1, 1), line(2, 0), line(0, 2)])
        self.assertEqual(cuts, [(Q(1, 2), 0), (Q(1, 2), 1)])
        self.assertEqual([a.policy_id(cuts, Q(i, 2)) for i in range(3)], [0, 1, 2])

    def test_precedence_and_identical_values(self):
        left, right = line(0, 1), line(1, 0)
        self.assertEqual(a.changes([left, left, right]), [(Q(1, 2), 1)])
        self.assertEqual(a.changes([right, left, right]), [(Q(1, 2), 0)])

    def test_endpoint_only_winners(self):
        self.assertEqual(
            a.changes([line(0, 1), line(1, 0), line(1, 1)]),
            [(Q(0), 1), (Q(1), 0)],
        )

    def test_three_bit_and(self):
        # One flip distinguishes the three immediate neighbors of 111.
        self.assertEqual(
            a.minimum([0] * 7 + [1]), {"now": 2, "one_flip": 5, "arbitrary": 8}
        )

    def test_parity_needs_only_two_states(self):
        self.assertEqual(
            a.minimum([0, 1, 1, 0]), {"now": 2, "one_flip": 2, "arbitrary": 2}
        )

    def test_memoryless_filter(self):
        self.assertEqual(a.beliefs(Q(1, 2), 2), [Q(1, 14), Q(49, 86)] * 2)

    def test_alternating_tie_and_paid_action(self):
        # Both equal-bit words restore equal odds when causes alternate.
        probs = a.beliefs(Q(1), 2)
        self.assertEqual(probs[0], Q(1, 2))
        self.assertEqual(probs[3], Q(1, 2))
        self.assertGreater(probs[1], Q(1, 2))
        self.assertLess(probs[2], Q(1, 2))
        result = a.row(Q(1), 2, [(Q(1, 2), 1)])
        self.assertEqual(result["cause"]["now"], 2)
        self.assertEqual(result["F"]["now"], 2)
        self.assertEqual(result["both"]["now"], 3)
