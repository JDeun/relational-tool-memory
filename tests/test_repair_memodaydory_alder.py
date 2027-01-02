import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_alder as a


class Alder(unittest.TestCase):
    def test_zero_signal(self):
        z = a.compare(F(2, 3), "P")
        self.assertEqual(z["minus"], z["plus"])
        self.assertEqual(z["bayes"], F(1, 2))

    def test_perfect_common_sign(self):
        self.assertEqual(a.compare(F(1), "UV")["tv"], 0)

    def test_source_probe(self):
        z = a.compare(F(1, 3), "K")
        self.assertEqual((z["tv"], z["bayes"]), (F(7, 8), F(15, 16)))

    def test_pairwise_moment(self):
        for source, expect in ((-1, -F(5, 32)), (1, F(15, 32))):
            law = a.distribution(source, F(1, 3), "U")
            self.assertEqual(
                sum(signs[0] * signs[3] * p for signs, p in law.items()), expect
            )

    def test_marginal(self):
        full = a.distribution(1, F(2, 5), "VP")
        reduced = a.distribution(1, F(2, 5), "V")
        for v, mass in reduced.items():
            self.assertEqual(mass, full[v + (-1,)] + full[v + (1,)])

    def test_invalid(self):
        for probes in ("UPK", "UU", "Q"):
            with self.assertRaises(ValueError):
                a.distribution(-1, F(1, 3), probes)
