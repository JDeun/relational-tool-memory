import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_feedback as trial


class FeedbackTest(unittest.TestCase):
    def setUp(self):
        self.full = np.full((2, 8, 3), 0.25)
        self.a = np.full((2, 3, 64, 8, 3), 0.26)
        self.a[..., 0, :2] = 0.24

    def test_ties_cost_and_repeats(self):
        self.a[0, 0, 0, 0, 0] = 0.251
        self.a[0, 0, 1, 0, 1] = 0.25099
        self.a[1, 0, 2, 0, 1] = 0.25
        self.a[1, 0, 3, 7, 1] = 0.24
        self.a[1, 0, 4, 5, 0] = 0.01
        flags = trial.qualify(self.a, self.full)
        np.testing.assert_array_equal(
            flags[0, :5], [[0, 0, 0], [1, 0, 1], [0, 0, 0], [1, 1, 0], [1, 1, 1]]
        )
        self.assertTrue(flags[1:].all())
        with self.assertRaises(ValueError):
            trial.qualify(self.a[:, :, :63], self.full)

    def test_all_seeds_at_largest_size_only(self):
        p = np.broadcast_to(self.a[:, None], (3, 2, 2, 3, 64, 8, 3)).copy()
        est = np.full((3, 2, 3, 64, 8, 3), 0.5)
        full = np.broadcast_to(self.full, (3, 2, 8, 3))
        p[:, 1, 1, 0, :, 0, 0] = 0.27
        p[1, 1, 1, 2, :4, 0, 0] = 0.27
        p[:, 0, 1, :, :, 0, 0] = 0.2
        p[0, 1, 1, 2, :5, 1, 0] = 0.20
        doc, flags = trial.describe(p, est, full, [0.192, 3.072, 49.152])
        self.assertTrue(doc["improved"])
        self.assertFalse(doc["pass"])
        self.assertEqual(flags[1, 2, :, 0].sum(), 60)
        self.assertAlmostEqual(doc["stale"]["mean"][2][0][1][0][0], 0.2)
        self.assertEqual(doc["paybackPooled"], [20, 308, 4916])
        p[1, 1, 1, 2, 4, 0, 0] = 0.27
        self.assertFalse(
            trial.describe(p, est, full, [0.192, 3.072, 49.152])[0]["improved"]
        )

    def test_no_savings(self):
        self.assertIsNone(trial.payback(1, 0))
        self.assertIsNone(trial.payback(1, -0.01))
        self.assertEqual(trial.payback(0.5, 0.25), 2)
