import unittest

import numpy as np
import rtm_repair_keybudget_policy as p


class Budget(unittest.TestCase):
    def setUp(self):
        self.r = {"tokens": np.full(320, 51), "logits": np.zeros((25, 320, 2))}
        self.old = np.zeros((160, 2, 9), np.int8)

    def test_single_display_not_pooled(self):
        self.r["logits"][5, 64:66, 0] = [9, 3]
        self.r["logits"][6, 64:66, 0] = [3, 2]
        self.old[32, 0, [3, 2, 1]] = [1, -1, 1]
        y, t = p.bind(self.r, 1, self.old)
        self.assertEqual(y.shape, (128, 2, 2, 6))
        np.testing.assert_array_equal(y[0, :, :, 0], [[1, -1], [-1, 1]])
        np.testing.assert_array_equal(y[0, :, 0][:, [1, 4, 5]], [[1, -1, 1]] * 2)
        self.assertFalse(y[1:].any())
        self.assertTrue((t == 102).all())

    def test_swapped_key_and_choice(self):
        self.r["logits"][24, 64::2, 1] = 1
        self.r["logits"][1, 65::2, 0] = 1
        y, _ = p.bind(self.r, 0, self.old)
        self.assertTrue((y[:, 0, 0, 2] == 1).all())
        self.assertTrue((y[:, 1, 0, 3] == -1).all())
        self.assertFalse(y[:, 1, :, 2].any())

    def test_reject_unequal_cost(self):
        self.r["tokens"][67] -= 1
        with self.assertRaises(ValueError):
            p.bind(self.r, 0, self.old)

    def test_reject_missing_variant(self):
        with self.assertRaises(ValueError):
            p.bind(self.r, 9, self.old)
