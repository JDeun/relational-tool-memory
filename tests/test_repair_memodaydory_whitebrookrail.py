import unittest

import rtm_repair_memodaydory_whitebrookrail as d


class Weighted(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trained = d.a.c.fit(179156001)
        cls.params, cls.rules = d.train(179156001, cls.trained, 64)

    def test_cap(self):
        self.assertTrue(
            all(0 <= v[1] <= self.params[0] + 1e-8 for v in self.params[1].values())
        )

    def test_policy(self):
        self.assertEqual(len(self.rules), 5)
        self.assertEqual(set(self.rules), set(self.params[1]))

    def test_rank(self):
        for k in range(8):
            res = d.a.trial(179156101 + k, k, self.trained, self.params, 48, self.rules)
            self.assertEqual(res["groups"]["cross"][0][2:], [0, 0])
