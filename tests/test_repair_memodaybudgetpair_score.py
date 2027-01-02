import unittest

import numpy as np
from rtm_repair_memodaybudgetpair_policy import allocate
from rtm_repair_memodaybudgetpair_score import compare


class BudgetTest(unittest.TestCase):
    def setUp(self):
        self.c = np.tile([1] * 3 + [0] * 5, 8)
        self.p = np.zeros((3, 64, 4), dtype=int)
        self.t = np.repeat([[0], [50], [100]], 64, axis=1)

    def trial(self):
        return compare(
            allocate(self.c),
            self.p,
            np.ones((3, 64)),
            self.t,
            self.c,
            np.zeros((64, 4)),
        )

    def test_perfect_confirmation(self):
        self.p[1, self.c == 1] = 1
        self.p[[0, 2], 3] = 1
        s = self.trial()
        np.testing.assert_array_equal(s["gain"], [96, 0, 0])
        np.testing.assert_array_equal(s["loss"], [0, 0, 4])
        self.assertTrue(s["passed"])
        self.assertEqual(s["hits"][3], 256)

    def test_invalid(self):
        self.t[1, 3] = 20
        with self.assertRaises(ValueError):
            self.trial()
        self.t[2, 3] = 40
        with self.assertRaises(AssertionError):
            self.trial()
