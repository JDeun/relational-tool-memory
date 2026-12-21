"""Tests for ambiguity and conditional utility on the controlled mechanism set."""

import unittest
from fractions import Fraction

import numpy as np
import rtm_repair_cause_balance as balance
import rtm_repair_cause_limit as limit
import rtm_repair_cause_shift as shift
import rtm_repair_cause_support as support


class TestInteraction(unittest.TestCase):
    def test_complement_alias(self):
        c = support.report()[1]
        answers = c["answers"][:, 20:]
        self.assertEqual(len(np.unique(answers[:4].T, axis=0)), 2)
        self.assertEqual(len(np.unique(answers[4:].T, axis=0)), 6)
        self.assertEqual(len(np.unique(answers.T, axis=0)), 12)
        np.testing.assert_array_equal(answers[4:, ::2], answers[4:, 1::2][:, ::-1])

    def test_nominal_recovery(self):
        c = support.report()[1]
        context, w, y = limit.evidence(c, True)
        z = {"context": context, "target": y, "weight": w}
        nominal = shift.masses(c, z, 2, 2)
        np.testing.assert_array_equal(nominal, w * (2**4) * (2**5))
        credit = balance.credits(c, z, w)
        selected = balance.choose(credit, 0)
        np.testing.assert_allclose(selected.sum(1), 1.0)
        self.assertTrue((selected >= 0.0).all())

    def test_posterior_ties(self):
        weights = np.array([[2, 2, 0], [4, 1, 0]])
        binary = np.array([[0, 1, 1], [1, 0, 0]])
        value, divisor, credit = limit.outcomes(weights, binary, np.ones(3, bool))
        np.testing.assert_equal(value, [[2, 4], [2, 4]])
        np.testing.assert_equal(divisor, [[2, 1], [2, 1]])
        np.testing.assert_equal(credit.sum(-1), value * divisor)

    def test_more_options(self):
        c = support.report()[1]
        for mixed in (True, False):
            _, w, y = limit.evidence(c, mixed)
            z = limit.summarize(w, y, c["answers"], c["kind"])
            for column in range(2):
                rates = [Fraction(x) for x in z["fraction"][:, column, 0]]
                self.assertGreaterEqual(min(rates[1:]), rates[0])
                self.assertGreaterEqual(rates[-1], max(rates[:-1]))
                self.assertLessEqual(rates[-1], 1)

    def test_selection_is_permutation_invariant(self):
        credit = np.array([[[11, 1, 5], [12, 0, 5], [11, 1, 5]]])
        np.testing.assert_allclose(balance.choose(credit, 0), 1 / 3)
        np.testing.assert_equal(balance.choose(credit, 29), [[0.5, 0, 0.5]])
