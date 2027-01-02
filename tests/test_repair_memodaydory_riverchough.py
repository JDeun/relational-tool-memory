import unittest

import rtm_repair_memodaydory_riverchough as t


class Adaptive(unittest.TestCase):
    def test_rank(self):
        for r in t.study():
            a, b, c, d, e = map(t.Q, r["hits"])
            self.assertTrue(d >= max(b, c) >= a >= e)
