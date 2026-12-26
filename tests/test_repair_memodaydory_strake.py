import unittest

import rtm_repair_memodaydory_strake as c


class StrakeTests(unittest.TestCase):
    def test_disjoint(self):
        a, b = (
            {s + i for s in seeds for i in (0, 10000000)}
            for seeds in (c.SEEDS, c.fit.SEEDS)
        )
        self.assertEqual(len(a), 8)
        self.assertTrue(a.isdisjoint(range(1542101, 1542105)))
        self.assertTrue(a.isdisjoint(b))
