import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_arctictern as a


class ArcticTernTest(unittest.TestCase):
    def test_audit_outcomes_are_separate_from_epoch_drift(self):
        self.assertEqual(
            a.branches(Q(7, 8), True),
            ((Q(11, 16), Q(21, 22)), (Q(5, 16), Q(7, 10))),
        )
        self.assertEqual(a.predict(Q(7, 10), Q(1, 8)), Q(13, 20))
        self.assertEqual(a.predict(Q(7, 10), Q(1, 2)), Q(1, 2))

    def test_one_event_uses_the_lower_action_on_ties(self):
        self.assertEqual(a.best(Q(119, 240)).action, 0)
        self.assertEqual(a.best(Q(41, 80)).action, 1)
        self.assertEqual(a.best(Q(1, 2)).net, Q(24577, 32768))
        for state in (False, True):
            for action in range(3):
                self.assertEqual(
                    a.enumerated(state, action), a.event(Q(state), action).net
                )

    def test_terminal_check_fee_at_indifference(self):
        # Prior 1/2 gives posterior 3/4 or 1/4 with equal probability.
        # Gross gains are 59/16384 and 0 respectively, versus 1/32768 idle.
        q = Q(1, 2)
        for fee, gain, audit in (
            (Q(0), 59, True),
            (Q(58, 32768), 1, False),
            (Q(100, 32768), 1, False),
        ):
            expected = Q(3, 4) + Q(gain, 32768)
            self.assertEqual(a.optimizer(fee)(1, q), (expected, audit))
            self.assertEqual(a.direct(1, fee, q), expected)

    def test_one_epoch_no_probe_with_known_action(self):
        gross = a.schedules(1)
        self.assertEqual(gross, (a.best(a.PRIOR).net,) * 2)
        self.assertEqual(a.periods(5, 3), [1, 3])
        self.assertEqual(a.periods(0, 3), [])

    def test_drift_reweights_frozen_actions(self):
        actual = a.evaluate(2, Q(0), Q(1, 2), lambda t, q: False)
        self.assertEqual(actual["action_counts"], [0, 0, 2])
        self.assertEqual(actual["audits"], 0)
        self.assertEqual(actual["reopen"], 0)
        self.assertEqual(
            actual["mean_net"], (a.event(a.PRIOR, 2).net + a.event(Q(1, 2), 2).net) / 2
        )
