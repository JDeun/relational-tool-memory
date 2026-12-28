import unittest

import rtm_repair_memodaydory_gingergull as t


class Mix(unittest.TestCase):
    def test_equal(self):
        for j in range(1, 5):
            h = t.trial(j, (10, 10))["hits"]
            self.assertEqual(h[0], h[1])

    def test_one(self):
        for pair in t.PAIRS:
            self.assertEqual(len(set(t.trial(1, pair)["hits"])), 1)
