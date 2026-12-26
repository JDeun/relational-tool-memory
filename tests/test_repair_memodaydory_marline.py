import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_marline as m


class MarlineTest(unittest.TestCase):
    def test_shared_error(self):
        # G=R=0 gives (S,C)=(U,V). Half-copy averages 9/16 and 3/4.
        for twice_rho, expected in enumerate(((18, 6), (21, 3), (24, 0))):
            self.assertEqual(
                tuple(m.likelihood((0, 0), (0,), (c,), twice_rho) for c in (0, 1)),
                expected,
            )
            self.assertEqual(m.likelihood((0, 0), (1,), None, twice_rho), 1)

    def test_path_and_flip(self):
        # S=C=0 with full copying pins R=0 and gives P(G=1)=1/4.
        # After the flips P(G=1)=5/16 and P(R=1)=1/8.
        path, mass, scale = next(m.histories(1, 2, 2))
        self.assertEqual(path, ("0/0", "0"))
        self.assertEqual(F(sum(mass), scale), F(73, 512))
        self.assertEqual(
            [F(weight, scale) for weight in mass],
            [F(x, 2048) for x in (231, 11, 35, 15)],
        )

    def test_shared_latent(self):
        # Two pairs of zeros have probability 5/64. Next P(G=1)=1/5,
        # and each signal is zero with probability 11/16 or 5/16 given G.
        path, mass, scale = next(m.histories(2, 2, 2))
        self.assertEqual(path, ("00/00", "00"))
        self.assertEqual(F(sum(mass), scale), F(509, 16384))

    def test_display_and_projection(self):
        w = (3, 1, 1, 3)
        self.assertEqual(m.slopes((0,), w), {"single0": ((3, 1),)})
        self.assertEqual(m.slopes((1,), w), {"single1": ((-1, -3),)})
        pair = m.slopes((0, 1), (9, 3, 3, 1, 1, 3, 3, 9))
        self.assertEqual(pair["jointFirst"], ((12, 4),))
        self.assertEqual(pair["jointFull"], ((-15, -7), (3, 3), (19, 19), (-7, -15)))

    def test_intersections(self):
        for sign in (-1, 1):
            full, restricted = m.minima(((2, 0), (0, sign)))
            self.assertEqual(full, (F(2, 3), F(2, 3)))
            self.assertEqual(full, restricted)
        self.assertEqual(m.minima(((1, -2), (2, -4)))[0], (0, F(1, 3)))
        self.assertEqual(m.minima(((0, 0),))[0], (0, F(1, 2)))

    def test_weighted_counts_and_closed_threshold(self):
        # Restricted minima are 1/256, 0 and 1/16. Only the second
        # path has an interior zero, since the first vanishes at a=0.
        result = m.summarize(
            [
                (("0",), ((0, 1),), 16, 64),
                (("1",), ((1, -1),), 32, 64),
                (("2",), ((1, 1),), 16, 64),
            ]
        )
        self.assertEqual(result["interiorZero"]["count"], 1)
        self.assertEqual(result["interiorZero"]["probability"], F(1, 2))
        restricted = result["restricted"]
        self.assertEqual(restricted["atMost1Over256Probability"], F(3, 4))
        self.assertEqual(restricted["zeroProbability"], F(1, 2))
        self.assertEqual(restricted["smallestPositive"]["minimum"], F(1, 256))
        self.assertEqual(restricted["smallestPositive"]["a"], F(1, 16))
        with self.assertRaises(ArithmeticError):
            m.summarize([(("0",), ((1, 0),), 1, 2)])
