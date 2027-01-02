import unittest

import numpy as np
from rtm_repair_pricecal_score import frontier


class Ceiling(unittest.TestCase):
    def test_interpolate(self):
        r = np.array([0.2, 0.22, 0.14, 0.18, 0.21])
        self.assertEqual(frontier(r, 0), 0.2)
        self.assertAlmostEqual(frontier(r, 8), 0.185)
        self.assertAlmostEqual(frontier(r, 16), 0.17)
        self.assertAlmostEqual(frontier(r, 24), 0.155)
        self.assertEqual(frontier(r, 48), 0.14)

    def test_skip_spending(self):
        r = np.array([0.2, 0.12, 0.14, 0.18, 0.21])
        self.assertEqual(frontier(r, 32), 0.12)
        self.assertAlmostEqual(frontier(r, 8), 0.16)
        with self.assertRaises(ValueError):
            frontier(r, -1)
