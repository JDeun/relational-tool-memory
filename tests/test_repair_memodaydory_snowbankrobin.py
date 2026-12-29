import unittest

import rtm_repair_memodaydory_snowbankrobin as m


class TestIsolation(unittest.TestCase):
    def test_replicates(self):
        for i in range(7):
            _, out = m.replica(198356001, i, 32, (0, 7))
            self.assertEqual(len(out), 2)

    def test_separate(self):
        sim = set()
        fit = set()
        for s in m.SEEDS:
            for offset in set(m.OFFSETS):
                fit.add(s + offset + 50)
                for k in range(8):
                    sim.add(s + offset + 100 * k)
        self.assertTrue(sim.isdisjoint(fit))
        self.assertEqual(len(sim), 96)
        self.assertEqual(len(fit), 12)
