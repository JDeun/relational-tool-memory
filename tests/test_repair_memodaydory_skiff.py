import unittest
from fractions import Fraction as Q
from itertools import product

import rtm_repair_memodaydory_skiff as s


class TestSkiff(unittest.TestCase):
    def test_clean_and_confounded(self):
        self.assertEqual(s.mismatch(Q(1, 4), 1, Q(0)), Q(1, 4))
        self.assertEqual(s.mismatch(Q(0), 3), 1 - s.E)
        self.assertEqual(s.mismatch(Q(1), 2), s.E)
        self.assertEqual(s.mismatch(Q(3, 4), 1, Q(7, 20)), Q(3, 8))
        self.assertEqual(s.infer(Q(3, 8), Q(1, 2), 1, 3), (Q(5, 16), Q(1, 2)))
        self.assertEqual(s.infer(Q(1, 2), Q(1, 2), 1, 2), (Q(1, 2), None))
        with self.assertRaises(ValueError):
            s.infer(Q(1, 2), Q(1, 2), 3, 3)

    def test_one_tool(self):
        # With one tool clipped p is 1-Z. Here Z is fair.
        row = s.known_error(Q(1, 2), 1, 3)
        self.assertEqual(row["mse"], Q(1, 4))
        self.assertEqual(row["bias"], 0)
        self.assertEqual(row["clipped"], 1)
        self.assertEqual(row["rawMSE"], Q(16, 9))

    def test_two_random_tools(self):
        # For p=1/2 the six joint probabilities use denominator 48.
        pairs = [(-5, 10), (11, 6), (-10, 9), (22, 7), (-15, 8), (33, 8)]
        counts = {}
        for (i, x), (j, y) in product(pairs, repeat=2):
            counts[i + j] = counts.get(i + j, 0) + x * y
        self.assertEqual(dict(s.random_scores(Q(1, 2), 2)), counts)

    def test_unknown_error(self):
        # One first and one last. First mismatch makes estimate neutral.
        x = s.two_times(Q(1, 2), 2)
        self.assertEqual(x["neutral"], Q(3, 8))
        self.assertEqual(x["negativeIntercept"], Q(5, 16))
        self.assertEqual(x["bias"], 0)
        self.assertEqual(x["mse"], Q(5, 32))
