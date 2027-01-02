import unittest
from fractions import Fraction
from itertools import product

import rtm_repair_memodaydory_cashew as cashew


class CashewTest(unittest.TestCase):
    def test_independent_bits(self):
        weights = cashew.prior(Fraction(1, 4))
        self.assertEqual(
            weights, tuple(Fraction(n, 64) for n in (27, 9, 9, 3, 9, 3, 3, 1))
        )

    def test_control_changes_only_transmitted_noise(self):
        normal = cashew.positive((-1, 1, -1, 1))
        flipped = cashew.positive((-1, 1, -1, -1))
        self.assertEqual(normal[::2], flipped[::2])
        self.assertEqual(normal[0], Fraction(17, 32))
        self.assertEqual(normal[-1], Fraction(17, 32))
        self.assertEqual(flipped[-1], Fraction(29, 32))

    def test_both_calibration_outcomes(self):
        weights = (Fraction(1, 2),) * 2 + (Fraction(0),) * 6
        control = (1, 1, 1, -1)
        (p_no, no), (p_yes, yes) = cashew.branches(weights, control)
        self.assertEqual((p_no, p_yes), (Fraction(11, 32), Fraction(21, 32)))
        self.assertEqual(no[:2], (Fraction(5, 22), Fraction(17, 22)))
        self.assertEqual(yes[:2], (Fraction(9, 14), Fraction(5, 14)))
        expected = p_no * Fraction(5**2 + 17**2, 22**2) + p_yes * Fraction(
            9**2 + 5**2, 14**2
        )
        self.assertEqual(cashew.purity(weights, control), expected)

    def test_question_mass(self):
        mass, posterior = cashew.question(1, -1, -1)
        self.assertEqual(mass * posterior[2], Fraction(12 * 11 * 9, 4 * 16**3))
        self.assertEqual(sum(posterior), 1)
        self.assertEqual(
            sum(cashew.question(*q)[0] for q in product((-1, 1), repeat=3)), 1
        )

    def test_ties_and_flip_cost(self):
        half = Fraction(1, 2)
        answers = (half, half, Fraction(0), Fraction(0))
        self.assertEqual(cashew.best_answer(answers)[0], (-1, -1))
        marginal = (Fraction(33, 64), Fraction(31, 64), half, half)
        useful = (Fraction(3, 4), Fraction(1, 4), half, half)
        self.assertEqual(cashew.decide(answers, marginal, marginal), (half, 0, 0))
        self.assertEqual(cashew.decide(answers, useful, useful), (Fraction(3, 4), 1, 0))
        result = cashew.decide(answers, marginal, useful)
        self.assertEqual(result, (Fraction(3, 4), 1, 1))
        self.assertEqual(result.net, Fraction(47, 64))

    def test_known_device_makes_all_controls_tie(self):
        weights = cashew.prior(Fraction(0))
        prediction = cashew.predict(weights)
        for mode in ("adaptive", "fixed", "gini", "passive"):
            wire = 1 if mode == "passive" else -1
            self.assertEqual(
                cashew.policy(weights, 1, mode), ((-1, -1, -1, wire), prediction)
            )
