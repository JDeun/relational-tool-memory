import unittest

import rtm_repair_memodaydory_shortwing as s


class Scores(unittest.TestCase):
    def test_arm(self):
        self.assertEqual(s.rates(s.rule(16, 0)), (96, 64))
        self.assertEqual(s.rates(s.rule(0, 1)), (64, 96))
        self.assertEqual(s.rates(0), (64, 64))
