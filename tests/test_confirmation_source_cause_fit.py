import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_cause_fit as f


class CauseFit(unittest.TestCase):
    def test_marginalization(self):
        rows = np.array([[4, 3, 6, 3], [2, 7, 2, 5], [0, 0, 0, 16]])
        data = np.array([[0.125, 0.25, 0.625], [0.25, 0.125, 0.625]])
        a = f.summaries(rows, data)
        np.testing.assert_array_equal(a[0], a[1])
        self.assertEqual(a[0, 9], 0.375)
        self.assertEqual(a[0, 0], 0.625)

    def test_frozen_shape(self):
        self.assertEqual(sum(t.numel() for t in f.model(12).parameters()), 148)
        self.assertEqual(f.model(12)[0].weight.shape, (16, 4))
