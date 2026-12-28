import unittest

import rtm_repair_memodaydory_dewprion as d


class Schedule(unittest.TestCase):
    def test_each(self):
        self.assertEqual(len(d.POLICIES), 26)
        for i, j in d.POLICIES[:-1]:
            v = d.schedule(2, (i, j))
            self.assertEqual(v.shape, (2, 8, 4))
            for a, count in zip((v[0, :4], v[0, 4:]), (i, j), strict=True):
                self.assertTrue(((a == 0).sum(1) == count).all())
                self.assertEqual((a == 1).sum(), (a == 2).sum())
