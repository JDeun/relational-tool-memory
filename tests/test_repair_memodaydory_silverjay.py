import unittest

import rtm_repair_memodaydory_silverjay as s


class Price(unittest.TestCase):
    def test_null(self):
        self.assertEqual(s.p.posterior(0, 0), (s.Q(1, 3),) * 3)
        self.assertEqual(s.PRICE, s.Q(7, 16))
