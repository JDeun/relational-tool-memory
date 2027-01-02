import unittest

import rtm_repair_memodaydory_owletnightjar as o


class Occupancy(unittest.TestCase):
    def test_cdf(self):
        self.assertEqual(o.probability(0), 0)
        self.assertEqual(o.probability(1), o.probability(-1))
        self.assertTrue(0 < o.probability(0.5) < o.probability(1) < 1)

    def test_pair(self):
        self.assertEqual(o.pair([1.0], 0.5), [0.25, 0.5, 0.25])
        self.assertEqual(o.q95([0.94, 0.06]), 1)
