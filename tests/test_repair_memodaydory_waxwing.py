import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_waxwing as w


class Calibration(unittest.TestCase):
    def test_one_channel_per_tool(self):
        perfect = (Q(1, 3), Q(1), Q(1))
        self.assertEqual(w.calibration(perfect), (Q(2, 3), 0, 0, Q(1, 3)))
        self.assertEqual(w.joint(perfect, 5), (Q(1, 3), 0, 0, 0))

    def test_training_likelihood(self):
        laws = [(Q(1, 3), Q(2, 3)), (Q(1, 2), Q(1, 2))]
        self.assertEqual(w.posterior(laws, ()), (1, (Q(1, 2), Q(1, 2))))
        self.assertEqual(w.posterior(laws, (0, 1)), (Q(17, 72), (Q(8, 17), Q(9, 17))))

    def test_exact_ties_prefer_no_check(self):
        # P(A) = 1/2. The hit gain on conflict is exactly the fee.
        delta = w.FEE / 2
        a, b = Q(1, 4) + delta, Q(1, 4) - delta
        row = a, b, b, a
        self.assertEqual(w.decision(row), "A")
        self.assertEqual(w.direct(row), "A")
        self.assertEqual(w.conflict(row, "AB"), w.conflict(row, "A"))

    def test_confirm_only_on_conflict(self):
        row = Q(1, 2), Q(0), Q(0), Q(1, 2)
        self.assertEqual(w.decision(row), "AB")
        self.assertEqual(w.outcome(row, "AB"), (1, Q(1, 2), 1 - w.FEE / 2))
        self.assertEqual(w.outcome(row, "A"), (Q(3, 4), 0, Q(3, 4)))
        self.assertEqual(w.direct(row[::-1]), "AB")
        self.assertEqual(w.direct((0, Q(1, 2), Q(1, 2), 0)), "BA")

    def test_shift_does_not_retrain(self):
        # One known training environment with uninformative probes.
        device = (Q(2, 3), Q(1, 2), Q(1, 2))
        result = w.scenario([device], 1)
        self.assertEqual(result["training_count_patterns"], 4)
        self.assertEqual(result["action_disagreement_mass"], 0)
        self.assertIsNone(result["largest_conditional_plugin_loss"])
        scores = result["scores"]
        self.assertEqual(scores["same"]["full"]["hit"], Q(5, 6))
        self.assertEqual(scores["shift"]["full"]["hit"], Q(2, 3))
        self.assertEqual(scores["shift"]["known"]["hit"], Q(5, 6))
