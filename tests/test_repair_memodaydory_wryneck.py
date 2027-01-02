import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_wryneck as w
from rtm_repair_memodaydory_fantail import estimate


class TestWryneck(unittest.TestCase):
    def test_untrusted_first_event(self):
        current = (1, -1)
        past = (-1, -1)
        for head in (-1, 1):
            hidden = tuple(w.cases((head, *past), current))
            value, answers = w.decide(hidden, "stop", Q(0))
            mean = estimate(Q(1, 4), past, current)
            self.assertEqual(value, (1 + abs(mean)) / 2)
            self.assertEqual(answers, {None: -1})
            for action in ("correction", "reversal"):
                noisy, decisions = w.decide(hidden, action, Q(1, 2))
                self.assertEqual(noisy, value - w.COST[action])
                self.assertEqual(decisions, {-1: -1, 1: -1})

    def test_check_semantics(self):
        hidden = ((True, False, Q(-3, 4), Q(1, 2)), (False, True, Q(3, 4), Q(1, 2)))
        self.assertEqual(w.decide(hidden, "stop", Q(0)), (Q(1, 2), {None: 1}))
        self.assertEqual(
            w.decide(hidden, "correction", Q(1, 4)),
            (Q(11, 16) - Q(1, 128), {-1: -1, 1: 1}),
        )
        self.assertEqual(
            w.decide(hidden, "reversal", Q(0)), (Q(7, 8) - Q(2, 128), {-1: 1, 1: -1})
        )
        self.assertEqual(
            w.decide(hidden, "sample", Q(1, 2)), (Q(25, 32) - Q(4, 128), {-1: -1, 1: 1})
        )
