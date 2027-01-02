"""Hand checks of SPINETAIL likelihoods and score normalization."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_spinetail as s


class Hand(unittest.TestCase):
    def test_modes(self):
        self.assertEqual(
            s.training(1), {(1, 0): 25, (-1, 0): 17, (0, 1): 7, (0, -1): 15}
        )
        self.assertEqual(s.training(2)[0, 0], 2 * (25 * 17 + 7 * 15))

    def test_history(self):
        for j, t in enumerate((Q(3, 4), Q(1, 4))):
            for m, p, z in s.PATTERNS:
                k = 3 if m == 1 else 2
                a, b = (1 + t) / 2, (1 - t) / 2
                pos, neg = a**k * b ** (3 - k), b**k * a ** (3 - k)
                self.assertEqual((pos + neg) / 2, Q(p[j], 128))
                self.assertEqual(t * (pos - neg) / 2, Q(z[j], 2048))
        self.assertEqual(Q(*s.estimate(1, 1, (7, 15), (63, 15))), Q(78, 352))

    def test_always_low(self):
        err, width, sign, choice = s.scores([(0, 1, 1)], 1)
        self.assertGreater(err, 0)
        self.assertLess(width, Q(1, 10**26))
        self.assertEqual(sign, Q(1, 2) + Q(513 + 49 + 3 * (63 + 15), 4096))
        # Only the mode believed high is used, and only for positive majorities.
        self.assertEqual(choice, Q(2, 3) + (Q(49 + 3 * 15, 2048) - Q(1, 6)) / 4)
