import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_jacamar as j


class TestJacamar(unittest.TestCase):
    def test_history_shift_keeps_conditional_mean(self):
        estimate, stats = j.training(Q(1, 4), -1, "history", "observed")
        self.assertEqual(estimate, Q(1, 4))
        self.assertEqual(stats["logged"], Q(1, 8))

    def test_known_weight_cancels_selection(self):
        observed, stats = j.training(Q(0), 1, "agreement", "observed")
        self.assertEqual(observed, Q(3, 4))
        self.assertEqual(stats["logged"], Q(1, 2))
        estimate, _ = j.training(Q(0), 1, "agreement", "ipw")
        self.assertEqual(estimate, 0)

    def test_unsupported_and_independent_audit(self):
        diagnostic, stats = j.training(Q(1, 2), -1, "exclusive", "ipw")
        self.assertEqual(diagnostic, -1)
        self.assertEqual(stats["unsupported_used"], Q(3, 4))
        row = dict(stats, prior_mse=Q(9, 4), success=0, buy=0, cost=0, net=0)
        result = j.report(row, "ipw")
        self.assertIsNone(result["metrics"])
        self.assertEqual(result["support_only"]["prior_mse"], Q(9, 4))
        for method in ("audit", "union_ipw"):
            estimate, stats = j.training(Q(1, 2), -1, "exclusive", method)
            self.assertEqual(estimate, Q(1, 2))
            self.assertEqual(stats["unsupported_log"], Q(3, 4))
            self.assertEqual(stats["unsupported_used"], 0)
            self.assertEqual(stats["audit_new"], Q(3, 64))
            self.assertEqual(stats["union"], Q(19, 64))
