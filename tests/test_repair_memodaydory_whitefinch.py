import unittest

import rtm_repair_memodaydory_whitefinch as c


class Quantized(unittest.TestCase):
    def test_blind(self):
        self.assertEqual(c.trial(0, 0, "pair")["adapt"], "1/4")
        self.assertEqual(c.trial(1, 3, "single")["plain"], "1/2")
