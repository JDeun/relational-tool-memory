import unittest
from fractions import Fraction
from itertools import product

import rtm_repair_memodaydory_mango as mango


class MangoTest(unittest.TestCase):
    def test_normal_wire_leaves_prior_unchanged(self):
        control = (1, -1, 1, 1)
        self.assertEqual(mango.likelihoods(1, 1, control), (Fraction(7, 32),) * 2)
        for _, p in mango.posterior(1, 1, control):
            self.assertEqual(p, Fraction(1, 2))
        self.assertEqual(mango.concentration(1, 1, control), Fraction(1, 2))

    def test_two_posteriors_and_expected_concentration(self):
        control = (1, -1, 1, -1)
        self.assertEqual(
            mango.likelihoods(0, 0, control), (Fraction(27, 32), Fraction(15, 32))
        )
        self.assertEqual(
            mango.posterior(0, 0, control),
            (
                (Fraction(11, 32), Fraction(17, 22)),
                (Fraction(21, 32), Fraction(5, 14)),
            ),
        )
        expected = Fraction(11, 32) * Fraction(5**2 + 17**2, 22**2)
        expected += Fraction(21, 32) * Fraction(9**2 + 5**2, 14**2)
        self.assertEqual(mango.concentration(0, 0, control), expected)

    def test_history_masses_sum_to_one(self):
        accuracy = (13, 10, 12)
        mass = mango.hypotheses(accuracy, (1, -1, 1))
        self.assertEqual(mass[2], Fraction(13 * 10 * 4, 4 * 16**3))
        histories = product((-1, 1), repeat=3)
        self.assertEqual(sum(sum(mango.hypotheses(accuracy, h)) for h in histories), 1)

    def test_response_conditions_on_candidate_x(self):
        values = mango.responses(0, 0, Fraction(1), 1, -1)
        self.assertEqual(values, (Fraction(5, 32),) * 2 + (Fraction(15, 32),) * 2)

    def test_call_cost_weighted_by_history_mass(self):
        masses = (Fraction(1, 8), Fraction(1, 8))
        probabilities = (Fraction(3, 4), Fraction(1, 4))
        self.assertEqual(mango.call_value(masses, probabilities), Fraction(47, 256))

    def test_perfect_front_observations_leave_all_calibration_choices_tied(self):
        # A toy setting outside the registered grid.
        result = mango.evaluate((16, 16, 16, 0, 0))
        for key in ("active", "passive", "gini", "oracle"):
            self.assertEqual(result[key], "1")
        self.assertEqual(result["best"], (-1, -1, -1, -1))
        self.assertEqual(result["probe"], (-1, -1, -1, -1))
