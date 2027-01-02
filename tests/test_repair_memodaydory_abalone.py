import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_abalone as a


class PaidEvidence(unittest.TestCase):
    def setUp(self):
        self.uniform = (Q(1, 4),) * 4

    def test_known_sign(self):
        self.assertEqual(a.finish((Q(1), Q(), Q(), Q())), a.Value(1, 1, 0))

    def test_defer_tie(self):
        self.assertEqual(a.finish((Q(3, 4), Q(1, 4), Q(), Q())), a.Value(0, 0, 0))

    def test_clone(self):
        for _, s in a.branches(self.uniform, "force_A"):
            self.assertEqual(s[1] + s[3], Q(1, 2))

    def test_stop(self):
        result = a.one_step(self.uniform, Q(1))
        self.assertEqual(result[0], [a.STOP])

    def test_both_fees(self):
        z = a.fixed(self.uniform, ("force_A", "force_B"))
        self.assertEqual(z.calls, 2)
        self.assertEqual(z.net(Q(1, 10)), Q(11, 20))

    def test_partial_coverage(self):
        row = a.report(a.Value(Q(1, 4), Q(1, 2), Q(3, 2)), Q(1, 12))
        self.assertEqual(row["accuracy_when_answered"], Q(1, 2))
        self.assertEqual(row["net"], Q(1, 2))
