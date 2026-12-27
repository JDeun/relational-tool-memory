import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_croaker as m


def explicit(mean, left, decay):
    # Independent small tree with normalized probabilities rather than envelopes.
    skip = Q(5, 16) + Q(21, 64) * abs(mean)
    buy = Q(1, 2)
    if left > 1:
        skip += max(explicit(mean * Q(decay, 16), left - 1, decay))
        for z in (-1, 1):
            joint = [Q(1 + s * mean, 2) * Q(128 + 63 * z * s, 256) for s in (-1, 1)]
            new = (joint[1] - joint[0]) / sum(joint)
            buy += sum(joint) * max(explicit(new * Q(decay, 16), left - 1, decay))
    return skip, buy


class LocalChecks(unittest.TestCase):
    def test_envelopes(self):
        for decay in (15, 16):
            for left in (1, 2, 3):
                for mean in (Q(-1), Q(-1, 3), Q(), Q(4, 7), Q(7, 8), Q(1)):
                    factor = 64 * m.SCALE ** (left - 1) * mean.denominator
                    self.assertEqual(
                        tuple(Q(x, factor) for x in m.compare(mean, left, decay)),
                        explicit(mean, left, decay),
                    )

    def test_tie(self):
        self.assertFalse(m.request("greedy", Q(4, 7), 3))
        self.assertTrue(m.request("greedy", Q(1, 2), 3))
        self.assertFalse(m.request("future8", Q(-4, 7), 1))

    def test_unobserved(self):
        for a in (1, -1):
            self.assertEqual(m.respond("future8", Q(-2, 3), a), (-a, Q(-5, 8)))
            self.assertEqual(m.respond("static8", Q(-2, 3), a), (-a, Q(-2, 3)))
            self.assertEqual(m.respond("static8", Q(), a, -a), (-a, Q(-63, 128)))

    def test_deletion(self):
        self.assertEqual(
            m.deletion([3, -3, 1], 2),
            {"min": "-1/2", "max": "1", "positive": 1, "ties": 1},
        )
        self.assertEqual(m.net16((5, 2, 1, 0), 8), 50)
