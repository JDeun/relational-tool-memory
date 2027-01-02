import unittest

import rtm_repair_memodaydory_tidecurlew as h


class Cells(unittest.TestCase):
    def test_laws(self):
        self.assertEqual(len(h.LAWS), 3)
        self.assertEqual(len(h.SEEDS), len(h.RATES))
        self.assertAlmostEqual(sum(w * a**4 for a, w in h.LAWS[2]), 17 / 48)

    def test_order(self):
        self.assertEqual(h.LAWS[0][1][0], 1.0)
        self.assertEqual(h.LAWS[1][0][0], 0.0)
        self.assertFalse(set(h.SEEDS).intersection(h.f.SEEDS))
