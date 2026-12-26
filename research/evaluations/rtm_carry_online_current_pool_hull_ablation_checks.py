"""Check inference from nested families without assuming either optimum is exact."""

import unittest

import rtm_carry_online_current_pool_hull_ablation as test


class Nested(unittest.TestCase):
    def test_order(self):
        self.assertEqual(test.UNION[:4], test.BASIC)
        self.assertEqual(test.UNION[:8], test.DIRECT)
        self.assertEqual(set(test.UNION[8:]), set(test.hull.INTERNAL))
        self.assertFalse({"permuted", "linearized", "relationOff"} & set(test.UNION))

    def test_difference(self):
        small = {"lower": 1, "upper": 3}
        self.assertEqual(test.difference({"lower": 4, "upper": 6}, small), [1, 5])
        self.assertEqual(test.difference({"lower": 2, "upper": 4}, small), [0, 3])
        with self.assertRaises(AssertionError):
            test.difference({"lower": -2, "upper": 0}, small)


if __name__ == "__main__":
    unittest.main()
