import unittest

import numpy as np
from rtm_overlap_sharing import scores


class ExchangeTest(unittest.TestCase):
    def test_two_views(self):
        w = np.zeros((2, 2, 2, 2), int)
        for a in (0, 1):
            for b in (0, 1):
                w[a, b, b, a] = 1
        self.assertEqual(scores(w), [2, 2, 2, 4])

    def test_one_bit(self):
        w = np.zeros((2, 2, 2, 2), int)
        for a in (0, 1):
            for b in (0, 1):
                w[a, b, a, a ^ b] = 1
        self.assertEqual(scores(w), [2, 4, 2, 4])

    def test_both_tests_at_source(self):
        w = np.eye(4, dtype=int).reshape(4, 1, 2, 2)
        self.assertEqual(scores(w), [2, 4, 2, 4])
        self.assertEqual(scores(w.transpose(1, 0, 3, 2)), [2, 2, 4, 4])

    def test_random_crosscheck(self):
        rng = np.random.default_rng(513109901)
        for a in (1, 2, 4):
            for _ in range(10):
                values = scores(rng.integers(0, 8, size=(a, 4 // a, 2, 2)))
                self.assertLessEqual(values[0], values[-1])
