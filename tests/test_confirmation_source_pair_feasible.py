import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_pair_feasible as test


class TestJointFeasibility(unittest.TestCase):
    def run_case(self, caps):
        return test.decide(
            np.array([0.0, 0.5, 1.0]),
            np.array([[0.5, 0.1], [0.25, 0.25], [0.1, 0.5]]),
            np.array([0.1, 0.25, 0.1]),
            np.array(caps),
        )[0]

    def test_violation(self):
        self.assertTrue(self.run_case([0.2, 0.2, 0.5])["impossible"])
        self.assertTrue(self.run_case([0.4, 0.4, 0.1])["impossible"])

    def test_open(self):
        d = self.run_case([0.2, 0.3, 0.3])
        self.assertFalse(d["impossible"] or d["feasible"])

    def test_witness(self):
        self.assertEqual(self.run_case([0.3, 0.3, 0.25])["feasible"], [0.5])
        self.assertFalse(self.run_case([0.25, 0.25, 0.25 - 1e-12])["impossible"])
