import unittest

import rtm_repair_memodaydory_paleglenjay as r


class Matched(unittest.TestCase):
    def test_balance(self):
        for k in range(8):
            self.assertEqual(len({r.settings(i, k) for i in range(0, 16, 2)}), 8)
            for i in range(0, 16, 2):
                self.assertEqual(r.settings(i, k), r.settings(i + 1, k))

    def test_exchange(self):
        seed = 290166001
        coef = r.m.fit(seed + 50000, 1)[1]
        left, right = r.pair(seed, 0, 2, coef)
        self.assertEqual(left["choices"]["memory"], right["choices"]["exchange"])
        self.assertEqual(left["scores"]["memory"], left["scores"]["direct"])
        self.assertEqual(len(left["blocks"]), 5)
