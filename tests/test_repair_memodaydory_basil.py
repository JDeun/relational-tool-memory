"""Hand-sized checks for the BASIL enumerator and decision rules."""

import unittest
from fractions import Fraction
from itertools import islice

import rtm_repair_memodaydory_basil as basil

PLUS = (1, 1, 1)
MINUS = (-1, 1, -1)
HISTORY = (1, 1, 1, 1, 1)


class BasilTests(unittest.TestCase):
    def test_shared_atom_inverts_only_the_forward_wire(self):
        q = Fraction(4, 5)
        common = next(basil.events("common", q))
        forward = next(basil.events("forward", q))
        self.assertEqual(
            common.weight, 11 * 13 * 12 * 12 * 4 * 13 * 3 * 15 * 15 * 13 * 12
        )
        self.assertEqual((common.truth, common.history), (PLUS, HISTORY))
        self.assertEqual(common.replies["D-"], 1)
        self.assertEqual(forward, common._replace(replies={**common.replies, "D-": -1}))
        unshared = next(basil.events("forward", q, independent=True))
        self.assertEqual(unshared, common)

    def test_false_report_and_fresh_error(self):
        # Only report error and F are negative. L and the sharing gate are positive.
        def sample(**assumptions):
            atoms = basil.events("forward", Fraction(1, 5), **assumptions)
            return next(islice(atoms, 32 + 8, None))

        observed = sample()
        self.assertEqual(observed.history[-1], -1)
        self.assertEqual(observed.replies["D+"], 1)
        self.assertEqual(sample(perfect=True), observed._replace(history=HISTORY))
        fresh = sample(independent=True)
        self.assertEqual((fresh.replies["D+"], fresh.replies["D-"]), (-1, -1))

    def test_ties_in_answers_actions_and_cost(self):
        def pair(positive):
            return [
                basil.Event(positive, PLUS, HISTORY, {"stop": 0, "D+": 1, "D-": 1}),
                basil.Event(1, MINUS, HISTORY, {"stop": 0, "D+": -1, "D-": -1}),
            ]

        actions = ("stop", "D+", "D-")
        self.assertEqual(basil.learn(pair(1), basil.STOP)[HISTORY].answers[0], MINUS)
        self.assertEqual(basil.learn(pair(1), actions)[HISTORY].action, "D+")
        self.assertEqual(basil.learn(pair(63), actions)[HISTORY].action, "stop")

    def test_repairs_and_losses_are_paired_on_each_atom(self):
        actual = [
            basil.Event(3, PLUS, HISTORY, {"stop": 0, "D-": 1}),
            basil.Event(1, PLUS, HISTORY, {"stop": 0, "D-": -1}),
            basil.Event(2, MINUS, HISTORY, {"stop": 0, "D-": -1}),
        ]
        stop = basil.learn(actual, basil.STOP)
        active = basil.learn(actual, ("stop", "D-"))
        self.assertEqual(
            basil.score(actual, active, stop),
            {
                "joint": "5/6",
                "hit": "8/9",
                "net": "157/192",
                "calls": "1",
                "flip": "1",
                "D": "1",
                "V": "0",
                "K": "0",
                "fixed": "1/3",
                "lost": "1/6",
            },
        )

    def test_blind_pools_reports_but_compares_with_informed_stop(self):
        actual = [
            basil.Event(2, PLUS, HISTORY, {"stop": 0}),
            basil.Event(3, MINUS, (*HISTORY[:-1], -1), {"stop": 0}),
        ]
        stop = basil.learn(actual, basil.STOP)
        blind = basil.learn(actual, basil.STOP, blind=True)
        self.assertEqual(len(blind), 1)
        rates = basil.score(actual, blind, stop, blind=True)
        self.assertEqual(
            (rates["joint"], rates["lost"], rates["fixed"]), ("3/5", "2/5", "0")
        )
