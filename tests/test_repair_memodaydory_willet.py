import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_willet as w


class WilletTest(unittest.TestCase):
    def test_b_reliability_is_not_a_report_probability(self):
        a, b = w.mass(Q(2, 3), Q(4, 5), Q(1, 3), 5)
        self.assertEqual(a, Q(1, 3) * Q(2, 3) ** 5)
        self.assertEqual(b, Q(2, 3) * Q(1, 5) ** 5)

    def test_mirror_rules(self):
        self.assertEqual(len(set(w.RULES)), 8)
        for rule in w.RULES:
            self.assertTrue(all(rule[j] != rule[5 - j] for j in range(3)))
        best, scores = w.symmetric([(Q(i, 30), Q(5 - i, 30)) for i in range(6)])
        self.assertEqual(best, "BBBAAA")
        self.assertEqual(scores[best], Q(9, 10))

    def test_ties_use_no_probe_then_a(self):
        u = v = Q(2, 3)
        row = w.probe(Q(1, 2), Q(1, 2), u, v, fee=Q(1, 6))
        self.assertEqual(row["unpaid"], "A")
        self.assertFalse(row["request_on_conflict"])
        self.assertEqual(row["gross_value_on_conflict"], Q(1, 6))
        for p in w.interval(u, v, w.FEE):
            self.assertFalse(w.probe(p, 1 - p, u, v)["request_on_conflict"])

    def test_uninformative_probe_and_asymmetric_prior(self):
        row = w.environment(Q(1, 2), Q(1, 2), Q(2, 3))
        self.assertEqual(row["hit"]["asymmetric"], Q(5, 6))
        self.assertEqual(row["hit"]["symmetric"], Q(3, 4))
        self.assertEqual(row["net_gain"], 0)
        self.assertEqual(row["requests"], 0)

    def test_asymmetric_signal_cutoffs(self):
        u, v, fee = Q(2, 3), Q(5, 6), Q(1, 12)
        self.assertEqual(w.interval(u, v, fee), (Q(3, 10), Q(9, 14)))
        for p in (Q(3, 10), Q(9, 14)):
            self.assertFalse(w.probe(p, 1 - p, u, v, fee)["request_on_conflict"])
        self.assertTrue(w.probe(Q(1, 3), Q(2, 3), u, v, fee)["request_on_conflict"])

    def test_conflict_only_single_charge(self):
        # Choose a prior that exactly offsets a 3:2 support count.
        r = Q(2, 3)
        row = w.environment(r, r, Q(1, 3))
        self.assertEqual(row["probe_k"], [3])
        m = sum(w.mass(r, r, Q(1, 3), 3))
        self.assertEqual(row["requests"], m / 2)
        self.assertEqual(row["cost"], m / 256)
        self.assertEqual(row["net_gain"], (Q(1, 6) - w.FEE) * m / 2)
