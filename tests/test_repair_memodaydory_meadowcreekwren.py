import unittest

import rtm_repair_memodaydory_meadowcreekwren as t


class Risk(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = t.c.fit(178556001)
        cls.params = t.train(178556001, cls.model, 64)

    def test_fit(self):
        cap, p = self.params
        self.assertEqual(len(p), 5)
        self.assertTrue(all(v[1] <= cap + 1e-8 for v in p.values()))

    def test_splits(self):
        for k in range(8):
            v = t.trial(178556101 + k, k, self.model, self.params, 48)
            self.assertEqual(v["groups"]["cross"][0][2:], [0, 0])

    def test_query(self):
        self.assertEqual(
            set(t.POLICIES), {"memory", "version", "neutral", "simple", "random"}
        )
