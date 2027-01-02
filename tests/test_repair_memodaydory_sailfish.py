import unittest

import rtm_repair_memodaydory_sailfish as f


class Pooling(unittest.TestCase):
    def test_pool_before_deciding(self):
        law = {"a": (5, 1), "b": (2, 9)}
        hits, ties, changed, forced, witness = f.pooled(law, {(0,): ["a", "b"]})
        self.assertEqual((hits, ties, changed, forced), (10, 0, 6, 1))
        self.assertEqual(witness["pooled_decision"], -1)

    def test_strict_and_tie(self):
        row = f.pooled({"x": (1, 1), "y": (0, 2)}, {"group": ["x", "y"]})
        self.assertEqual(row, (3, 0, 2, 0, None))

    def test_tie_direction(self):
        self.assertEqual(f.decide((13, 13)), 1)

    def test_equal_opposition(self):
        row = f.pooled({"p": (5, 0), "q": (0, 5)}, {"group": ["p", "q"]})
        self.assertEqual(row[:4], (5, 10, 5, 1))
