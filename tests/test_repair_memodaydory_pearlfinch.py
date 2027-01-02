import unittest

import rtm_repair_memodaydory_pearlfinch as p


class Robust(unittest.TestCase):
    def test_transfer(self):
        v = p.prior((1, 2, 4, 8))
        self.assertEqual(v["blend"], (51, 39, 39, 51))
        self.assertEqual(v["either"], (9, 6, 6, 9))

    def test_ignorance(self):
        self.assertEqual(p.combine((1, 1, 1, 1), (2, 4, 1, 5)), (2, 4, 1, 5))
