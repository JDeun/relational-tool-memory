import unittest

import rtm_repair_memodaydory_bronzecrestrail as d


class Credit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, _, _ = d.y.fit(155256001, False, 128)
        cls.bank = d.v.build(cls.model)

    def test_all(self):
        for k in d.m.CASES:
            row = d.trial(155256100 + k, k, self.model, self.bank, 16)
            self.assertLess(row["error"], 2.0e-12)
            self.assertLessEqual(row["conditional"]["read"][1][-1], 2.0e-12)

    def test_no_lookahead(self):
        t, _, idx, obs, prior, _, _ = d.v.enter(self.model, 155256201, 4, 8)

        class Coins:
            coins = t.coins

        d.lock(Coins(), self.model, self.bank, idx, obs, prior)

    def test_tree(self):
        self.assertEqual(len(set(zip(d.REPLY, d.LEFT, d.RIGHT))), 18)
