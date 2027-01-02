import unittest
from itertools import permutations

import numpy as np
from rtm_repair_memodaylru_score import expected, misses
from rtm_repair_memodaylru_verify import count, distances, exact


class TestLRU(unittest.TestCase):
    def test_empty_and_eviction(self):
        self.assertEqual(misses([], 0), 0)
        self.assertEqual(misses("abacb", 2), 4)
        self.assertEqual(misses("abacb", 3), 3)
        self.assertEqual(misses("abc" * 3, 2), 9)
        self.assertEqual(misses("abc" * 3, 0), 9)
        with self.assertRaises(ValueError):
            misses([0], -1)

    def test_intervening(self):
        x = np.array([[0, 1, 0, 2, 0, 2], [0, 1, 2, 0, 1, 2]])
        d = distances(x, 3)
        np.testing.assert_array_equal(d, [[3, 3, 1, 3, 1, 1], [3, 3, 3, 2, 2, 2]])
        for c in range(6):
            np.testing.assert_array_equal(count(d, 3, c), [misses(row, c) for row in x])

    def test_formula(self):
        self.assertEqual(exact(3, 2), 90)
        for c in range(5):
            m = [misses(s, c) for s in set(permutations((0, 1, 2) * 2))]
            self.assertEqual(sum(m), len(m) * expected(3, 2, c))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            distances([[1, -1]], 2)
        with self.assertRaises(ValueError):
            distances([[1, 2]], 2)
