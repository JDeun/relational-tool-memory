import unittest

import rtm_repair_memodaydory_eaglehawk as e


class Meter(unittest.TestCase):
    def test_blind(self):
        self.assertEqual(e.inverse(1, 0, e.F(1, 8)), (None, None))
        self.assertEqual(e.stats(e.F(3, 4), e.F(0), e.F(1))[1], e.F(3, 4))
