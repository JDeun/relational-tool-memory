import unittest

import rtm_repair_memodaydory_rainspurfowl as r


class Code(unittest.TestCase):
    def test_one(self):
        self.assertIsNone(r.code(5))
        self.assertIsNotNone(r.code(6))
        for k in range(5):
            w = (k, k, k)
            for i in r.nearby(w):
                t = w, {i: r.base(w, i) ^ 3}
                self.assertEqual(r.learn(r.table(t).__getitem__), t)
