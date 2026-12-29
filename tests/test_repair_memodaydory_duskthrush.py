import unittest

import rtm_repair_memodaydory_duskthrush as m


class Timing(unittest.TestCase):
    def test_groups(self):
        t = [i for s in m.SEEDS for i in m.order(s)]
        self.assertEqual([t.count(k) for k in range(12)], [2] * 12)
        self.assertTrue(all(len(set(a)) == 3 for a in m.paths286()))

    def test_order(self):
        self.assertEqual(len(set(m.ARMS)), 20)
        for i in range(3):
            for j in range(2):
                self.assertEqual(set(m.modes(i, j)), set(m.ARMS))

    def test_suffix(self):
        self.assertEqual(
            [k.replace("_keep", "_rebuild") for k in m.ARMS[:10]], list(m.ARMS[10:])
        )
        self.assertIs(m.engine.run.fit.base, m.engine.base)
