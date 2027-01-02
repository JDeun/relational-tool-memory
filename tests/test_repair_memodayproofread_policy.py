import unittest

import numpy as np
from rtm_repair_memodayproofread_policy import allocate, recheck


class Corrections(unittest.TestCase):
    def test_budget(self):
        p = np.tile([0.8, 0.8, 0.8, 0.8, 0.8, 0.2, 0.8, 0.8], 8)
        selected = allocate(p, 1)
        np.testing.assert_array_equal(selected, p == 0.2)
        calls = []

        def ask(i):
            calls.append(i)
            return (2, 7, 7)

        original = np.zeros(64, int)
        log, corrected = recheck(original, selected, ask)
        np.testing.assert_array_equal(calls, np.arange(5, 64, 8))
        np.testing.assert_array_equal(log[selected == 0], -1)
        np.testing.assert_array_equal(corrected, selected)
        np.testing.assert_array_equal(original, 0)
        with self.assertRaises(ValueError):
            recheck(original, selected, lambda _: (7, 7, 7))
        with self.assertRaises(ValueError):
            recheck(original, 1 - selected, ask)
        self.assertEqual(len(calls), 8)

    def test_ties(self):
        p = np.full(64, 0.5)
        same = allocate(p, 13)
        np.testing.assert_array_equal(same, allocate(p, 13))
        np.testing.assert_array_equal(same.reshape(8, 8).sum(1), 1)
        p[3] = np.nan
        with self.assertRaises(ValueError):
            allocate(p, 13)
