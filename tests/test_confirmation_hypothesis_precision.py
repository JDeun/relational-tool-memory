import unittest

import rtm_carry_online_budget_confirmation_hypothesis_precision as s


class Precision(unittest.TestCase):
    def test_threshold_sign_change(self):
        old = {"means": [0, 2e-8, -1e-8, 9e-9, 5.0], "harm": [0, 1, 2, 3, 4]}
        new = {"means": [0, -1e-7, 0.0, -1e-7, 6.0], "harm": [1, 0, 2, 3, 4]}
        comp = s.compare(old, new)
        self.assertEqual(comp["changed"], [1, 2, 3])
        self.assertEqual(comp["changedAboveThreshold"], [1, 2])
        self.assertEqual(comp["harmDelta"], [1, -1, 0, 0, 0])
        self.assertEqual(s.compare(old, old)["maxScoreChange"], 0)

    def test_unaligned(self):
        with self.assertRaises(ValueError):
            s.compare({"means": [0.0]}, {"means": [0.0, 1.0]})
