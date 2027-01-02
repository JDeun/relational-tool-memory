"""Hand cases for the conditional likelihood calculation."""

import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_thyme as thyme


class ThymeTest(unittest.TestCase):
    def test_report_and_model_assumptions(self):
        q = F(1, 5)
        prob, shared = thyme.report(-1, q)
        self.assertEqual((prob, shared), (F(11, 16), F(9, 220)))
        for method, expected in (
            ("wrong", ("forward", shared)),
            ("perfect", ("common", 0)),
            ("blind", ("common", F(3, 20))),
            ("independent", ("common", 0)),
        ):
            self.assertEqual(
                thyme.assumptions(method, "common", shared, -1, q), expected
            )

    def test_initial_likelihood(self):
        mass = thyme.history(1, -1, -1, -1)
        self.assertEqual(mass[1, -1], F(11 * 13 * 12 * 4, 4 * 16**4))

    def test_only_forwarded_component_changes(self):
        for cause, action, numerator in (
            ("common", "D+", 233),
            ("common", "D-", 233),
            ("forward", "D+", 233),
            ("forward", "D-", 121),
        ):
            p = thyme.positive(action, 1, -1, 1, cause, F(1, 2))
            self.assertEqual(p, F(numerator, 256))

    def test_tied_actions_and_answers(self):
        mass = dict.fromkeys(thyme.TRUTHS, F(1, 4))
        self.assertEqual(thyme.answer(mass), (-1, -1))
        self.assertEqual(
            thyme.plan(mass, 1, "forward", F(3, 4), "active"),
            ("V+", ((-1, -1), (-1, 1))),
        )

    def test_intervention_can_beat_product_check(self):
        # With Y known, K gets 3/4. Flipping the wire gets (2*233 + 121)/768.
        mass = dict.fromkeys(thyme.TRUTHS, F(0))
        mass[-1, 1] = F(2, 3)
        mass[1, 1] = F(1, 3)
        for method, action in (("passive", "K+"), ("active", "D-")):
            self.assertEqual(
                thyme.plan(mass, 1, "forward", F(1, 2), method),
                (action, ((-1, 1), (1, 1))),
            )

    def test_call_improvement_exactly_equals_cost(self):
        # V identifies Y with probability 52/64. The current guess gets 51/64.
        mass = dict.fromkeys(thyme.TRUTHS, F(0))
        mass[-1, 1] = F(51, 128)
        mass[-1, -1] = F(13, 128)
        self.assertEqual(
            thyme.plan(mass, 1, "common", F(0), "active"),
            ("stop", ((-1, 1),)),
        )
