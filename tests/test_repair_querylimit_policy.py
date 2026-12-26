import unittest

import numpy as np
from rtm_repair_querylimit_policy import active_rows, schedule


class Selection(unittest.TestCase):
    def test_inclusive(self):
        ch = np.zeros((2, 50, 128), np.int8)
        ch[:, 7] = 1
        ch[:, 8] = -1
        u = np.tile([0.5, -0.5, 0.50001, -0.50001], 32)
        selected, decision = schedule(ch, u)
        np.testing.assert_array_equal(decision[0, 4, :4], [1, 1, -1, -1])
        self.assertTrue(selected[8].all())
        self.assertFalse(selected[0].any())

    def test_zero_check(self):
        raw = {
            "logits": np.zeros((20, 128, 2, 2)),
            "episode": np.zeros((20, 128, 2, 1)),
        }
        raw["logits"][7, 10, 0, 0] = 0.001
        with self.assertRaisesRegex(ValueError, "logits"):
            active_rows(raw)
        raw["episode"][7, 10, 0] = 0.01
        self.assertEqual(active_rows(raw)[0].sum(), 1)
