import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_fender as f


class FenderTests(unittest.TestCase):
    def test_one_tool_law(self):
        # Independent parameter marginals. Probe and test still share a tool.
        t = f.paired(0)
        self.assertEqual(f.categories(t), (120, 40, 40))
        self.assertEqual(t[0][0], 4 * (16**2 + 20**2 + 9**2 + 15**2))
        self.assertNotEqual(t[0][0], 3600)

    def test_ties(self):
        self.assertEqual(f.mode_index((3, 3, 3)), 1)
        self.assertEqual(f.mode_index((6, 5, 6)), 0)
        self.assertEqual(f.mean_lambda((0, 179, 31)), F(31, 280))
        self.assertFalse(f.ask((0, 179, 31)))
        self.assertTrue(f.ask((0, 180, 31)))

    def test_conditional_decision(self):
        self.assertEqual(f.margins(f.paired(0), 0), (-1696, 56, 56, -416))
        self.assertTrue(f.ask((1, 3, 1)))
        self.assertFalse(f.ask((1, 3, 4)))

    def test_toy_pair_histories(self):
        # Two previous tools. Three possible categories per tool, in order.
        rates = f.allocation(2)
        truth = [0, 0, 0]
        for a in range(3):
            for b in range(3):
                w = tuple(row[a] * row[b] for row in f.HISTORY)
                if f.mean_lambda(w) < F(31, 280):
                    for i, x in enumerate(w):
                        truth[i] += x
        self.assertEqual(rates["pairMean"], tuple(F(x, 40000) for x in truth))
