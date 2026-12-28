import unittest

import rtm_repair_memodaydory_peaktern as t


class Budget(unittest.TestCase):
    def test_limits(self):
        for n in (1, 2, 4):
            self.assertEqual(t.avg(n, 0), (t.c.Q(1, 2),) * 3)
            self.assertEqual(len(set(t.avg(n, n))), 1)
        self.assertEqual(t.avg(4, 1)[1], t.c.utility(t.LAW))
