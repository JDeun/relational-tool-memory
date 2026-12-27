import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_quetzal as q


class TestQuetzal(unittest.TestCase):
    def test_source_favored_but_its_command_is_noisier(self):
        path = {None: (Q(3, 8), Q(5, 8))}
        hit, guesses = q.answer(path, -Q(3, 4), Q(1, 4))
        self.assertEqual(guesses, {None: -1})
        self.assertEqual(hit, Q(9, 16))
        self.assertEqual(q.answer(path, Q(1, 4), Q(1, 4))[0], Q(5, 8))

    def test_source_joints_and_answer_tie(self):
        hidden = ((False, False, Q(-3, 4), Q(1, 4)), (True, True, Q(3, 4), Q(1, 4)))
        stop = q.branches(hidden, "stop", Q(0))
        self.assertEqual(q.answer(stop, -Q(3, 4), Q(3, 4)), (Q(1, 2), {None: 1}))
        check = q.branches(hidden, "reversal", Q(0))
        self.assertEqual(check, {-1: (Q(7, 16), Q(1, 16)), 1: (Q(1, 16), Q(7, 16))})
        self.assertEqual(q.answer(check, -Q(3, 4), Q(3, 4))[0], Q(25, 32))

    def test_tie_break_and_averaging(self):
        self.assertEqual(len(set(q.PAIRS)), 16)
        # The mean is known, so no check can improve the forecast.
        values, blind, source = q.plans(((True, False, Q(3, 4), Q(1)),), Q(1, 8))
        self.assertEqual((blind, source), ("stop", "stop"))
        for action, cost in q.COST.items():
            for pair in q.PAIRS:
                self.assertEqual(values[action][pair] + cost, values["stop"][pair])
