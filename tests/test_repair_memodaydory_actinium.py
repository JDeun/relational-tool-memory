"""Hand checks for marginal sign compression."""

import unittest

import rtm_repair_memodaydory_actinium as a


class MarginalTests(unittest.TestCase):
    def test_grid_and_moments(self):
        self.assertEqual(len(set(a.grid(2))), 10)
        self.assertEqual(a.moments((1, 2, 3, 4)), (4, 2, 0))

    def test_integer_boundaries(self):
        self.assertEqual(a.compare(-4, 5), 0)
        self.assertEqual(a.compare(4, -5), 0)
        self.assertEqual(a.compare(-5, 6), -1)
        self.assertEqual(a.compare(2, -3), -1)
        self.assertEqual(a.compare(0, 0), 0)

    def test_tie_after_final_sign(self):
        self.assertEqual(a.decode(5, -4, 0, 1, 1, -1)[1], 1)
        self.assertEqual(a.decode(-4, 5, 0, 1, 1, -1)[2], 1)
        self.assertEqual(a.decode(0, 0, 0, 0, -1, 1), (1, 1, 1, 1))

    def test_lost_interaction(self):
        positive = (1, 0, 0, 1)
        negative = (0, 1, 1, 0)
        for x in (-1, 0, 1):
            signs = [
                tuple(map(a.sign, a.direct(mass, (x, -1, 1))))
                for mass in (positive, negative)
            ]
            self.assertEqual(signs[0] != signs[1], x == 0)

    def test_against_truth(self):
        for mass in ((1, 0, 0, 0), (2, 1, 0, 2)):
            for case in a.CASES:
                self.assertEqual(
                    a.decode(*a.moments(mass), *case),
                    tuple(map(a.sign, a.direct(mass, case))),
                )

    def test_bits(self):
        self.assertEqual(a.minimum({1, 2, 3}), {"states": 3, "bits": 2})
