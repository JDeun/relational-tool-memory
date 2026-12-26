"""Hand-computed laws and policies for the exact CARAWAY scorer."""

import unittest
from fractions import Fraction

import rtm_repair_memodaydory_caraway as caraway
from rtm_repair_memodaydory_mint import Wiring

IDENTITY = Wiring(True, 0, (0, 1, 2), (0, 1, 2), (1,) * 7, 27, 8)


class CarawayTests(unittest.TestCase):
    def test_history_likelihood_and_conditional_sharing(self):
        table = caraway.joint(IDENTITY, Fraction(1, 4), (1, 1, 1, 1, 1))
        expected = Fraction(22 * 25 * 23 * 23 * (27 + 3 * 5), 4 * 4 * 32**5)
        self.assertEqual(table[0][3], expected)
        # Given M=+, P(L=+) = 27/42. Sharing occurs in half these cases.
        fresh = Fraction(30 * 29 + 2 * 3, 32**2)
        for index, shared in ((2, 29), (4, 3)):
            rate = Fraction(9, 28) * Fraction(shared, 32) + Fraction(19, 28) * fresh
            self.assertEqual(table[index][3], expected * rate)
        for action in range(1, 7):
            for truth in range(4):
                self.assertEqual(
                    table[2 * action - 1][truth] + table[2 * action][truth],
                    table[0][truth],
                )

    def test_raw_u_and_output_signs_in_permuted_ports(self):
        hw = IDENTITY._replace(
            target=1, z_order=(2, 0, 1), share=16, polarity=(1, 1, 1, -1, 1, -1, -1)
        )
        # Y=+ but displayed U=+ means the raw U was wrong. D also has polarity -.
        truth = (-1, 1, -1)
        rates = [caraway.positive(hw, truth, 1, 1, a) for a in range(1, 7)]
        self.assertEqual(rates, [Fraction(n, 32) for n in (8, 8, 29, 3, 25, 25)])
        common = hw._replace(forward=False)
        self.assertEqual(caraway.positive(common, truth, 1, 1, 4), rates[2])
        self.assertEqual(caraway.positive(hw, truth, -1, 1, 4), Fraction(37, 256))

    def test_tied_conditional_gain_can_include_repairs_and_losses(self):
        # One history. The first action is perfect. The second ties stopping.
        table = [
            [Fraction(1, 4), 0, 0, Fraction(3, 4)],
            [Fraction(1, 4), 0, 0, 0],
            [0, 0, 0, Fraction(3, 4)],
            [Fraction(1, 8), 0, 0, Fraction(1, 8)],
            [Fraction(1, 8), 0, 0, Fraction(5, 8)],
        ]
        policy = [[2, 1, 3, 0, 3, 0, 3, *([0] * 8)]]
        chosen = caraway.score(policy, [table], "adaptive")
        self.assertEqual(chosen["fixed"], Fraction(1, 8))
        self.assertEqual(chosen["lost"], Fraction(1, 8))
        self.assertEqual(chosen["joint"], Fraction(3, 4))
        self.assertEqual(chosen["hit"], Fraction(5, 6))
        self.assertEqual(chosen["net"], Fraction(47, 64))
        self.assertEqual(chosen["no_gain"], 1)
        self.assertEqual(chosen["flip"], 1)
        forced = caraway.score(policy, [table], "force")
        self.assertEqual(forced["fixed"], Fraction(1, 4))
        self.assertEqual(forced["joint"], 1)
        self.assertEqual(forced["no_gain"], 0)
        stopped = caraway.score(policy, [table], "stop")
        self.assertEqual(stopped["calls"], 0)
        self.assertEqual(stopped["net"], Fraction(3, 4))
        self.assertIsNone(stopped["no_gain_given_call"])
        mean = caraway.average([stopped, chosen, forced])
        self.assertEqual(mean["calls"], Fraction(2, 3))
        self.assertEqual(mean["no_gain"], Fraction(1, 3))
        self.assertEqual(mean["no_gain_given_call"], Fraction(1, 2))

    def test_no_gain_is_history_mass_before_cost(self):
        # A small positive gain on the second history still counts as a gain.
        def split(mass, gain):
            return [
                [mass - gain, 0, 0, gain],
                [mass - gain, 0, 0, 0],
                [0, 0, 0, gain],
            ]

        law = [split(Fraction(1, 4), 0), split(Fraction(3, 4), Fraction(1, 256))]
        policy = [[1, 1, 0, 0, 3, *([0] * 10)]] * 2
        chosen = caraway.score(policy, law, "adaptive")
        self.assertEqual(chosen["no_gain_histories"], 1)
        self.assertEqual(chosen["no_gain"], Fraction(1, 4))
        self.assertLess(chosen["net"], caraway.score(policy, law, "stop")["net"])
