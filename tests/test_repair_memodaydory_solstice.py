import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_solstice as s


class SolsticeTests(unittest.TestCase):
    def test_posterior(self):
        self.assertEqual(s.update(Q(1, 2)), (Q(43, 50), Q(49, 86), Q(1, 14)))

    def test_no_effect_for_known_cause(self):
        for initial, h, expected in (("U", Q(0), 1), ("U", Q(1), 0), ("D", Q(1), 1)):
            row = s.compare(initial, h, lambda q: q * q)
            self.assertEqual(row["prior_U"], expected)
            self.assertEqual(row["F"]["gain"], 0)
            self.assertIsNone(row["diagnosis"]["first"])

    def test_strict_fee(self):
        self.assertEqual(s.threshold(Q(1, 256)), 3)
        self.assertEqual(s.threshold(Q(1, 127)), 1)
        self.assertIsNone(s.threshold(Q(0)))

    def test_stable_leader_does_not_freeze_forecast(self):
        row = s.compare("D", Q(1, 4), lambda q: abs(q - Q(1, 4)))
        self.assertTrue(row["improves_without_switch"])
        self.assertEqual(row["diagnosis"]["gain"], 0)
        self.assertTrue(row["decisions"][0]["different"])

    def test_prior_tie(self):
        row = s.compare("U", Q(1, 2), s.diagnosis)
        self.assertFalse(row["same_strict_leader"])
        self.assertEqual(row["diagnosis"]["gain"], Q(3, 25))

    def test_mixture_before_decision(self):
        # Both causes give the same marginal (mass, A)=(2,0), but opposite
        # audit-conditioned response directions. At equal odds neither helps.
        up = ((1, 1), (1, -1))
        rows = [(up, up[::-1])]
        self.assertEqual(s.expected_net(Q(1, 2), rows, 2), Q(63, 128))
        self.assertEqual(s.expected_net(Q(1), rows, 2), Q(125, 128))
