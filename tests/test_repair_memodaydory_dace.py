import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_dace as d


class Identification(unittest.TestCase):
    def test_uniform_signs(self):
        model = d.Population(Q(1, 5), Q(2, 5), Q(1, 3), Q())
        self.assertEqual(set(d.observations(model, (0, 2, 3)).values()), {Q(1, 8)})

    def test_perfect_probe(self):
        model = d.Population(Q(1, 3), Q(2, 3), Q(1, 2), Q(1))
        law = d.observations(model, (0, 1))
        self.assertEqual(law[1, 1], Q(3, 8))
        self.assertEqual(law[-1, 1], Q(1, 8))

    def test_custom_inversion(self):
        # Construct moments independently of the observation enumerator.
        expected = d.Population(Q(1, 5), Q(4, 5), Q(2, 7), Q(4, 9))
        rho = [Q(4, 9) * (2 * Q(1, 5) ** i + 5 * Q(4, 5) ** i) / 7 for i in range(1, 5)]
        self.assertEqual(d.from_pairs(rho), expected)
        self.assertEqual(d.from_four(rho[:3], rho[1] * Q(4, 9)), expected)

    def test_singular(self):
        rho = [Q(1, 2) ** i for i in range(1, 5)]
        with self.assertRaises(ValueError):
            d.from_pairs(rho)
        with self.assertRaises(ValueError):
            d.from_four(rho[:3], rho[1])
        with self.assertRaises(ValueError):
            d.from_four([Q()] * 3, Q())

    def test_times(self):
        model = d.Population(Q(1, 3), Q(2, 3), Q(1, 2), Q(1))
        with self.assertRaises(ValueError):
            d.observations(model, (0, 0))
        with self.assertRaises(ValueError):
            d.observations(model, ())
