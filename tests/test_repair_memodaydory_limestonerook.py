import unittest

import rtm_repair_memodaydory_limestonerook as m


class Timing(unittest.TestCase):
    def test_groups(self):
        t = [i for s in m.SEEDS for i in m.order(s)]
        self.assertEqual([t.count(k) for k in range(12)], [2] * 12)
        self.assertTrue(all(len(set(a)) == 3 for a in m.paths288()))

    def test_order(self):
        self.assertEqual(len(set(m.ARMS)), 20)
        for i in range(3):
            for j in range(2):
                self.assertEqual(set(m.modes(i, j)), set(m.ARMS))

    def test_suffix(self):
        self.assertEqual(
            [k.replace("_keep", "_rebuild") for k in m.ARMS[:10]], list(m.ARMS[10:])
        )
        self.assertIs(m.engine.source.fit.base, m.engine.base)

    def test_seed(self):
        used = set()
        for s in m.SEEDS:
            for base in (11000, 71000):
                a = {s + base + 100 * (s % 1000 - 1) + idx for idx in m.order(s)}
                self.assertTrue(used.isdisjoint(a))
                self.assertTrue(all(base <= k - s < base + 300 for k in a))
                used.update(a)
        self.assertEqual(len(used), 48)
        self.assertEqual(
            m.ARMS[:4], ("memory_keep", "external_keep", "support_keep", "long_keep")
        )

    def test_parity(self):
        self.assertIs(m.candidate.previous, m.engine.run)
        self.assertIs(m.learn.train_routes, m.engine.run.train)
        self.assertEqual(m.ARMS[6:8], ("likelihood_keep", "discrete_keep"))
