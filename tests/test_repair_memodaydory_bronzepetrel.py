import unittest

import rtm_repair_memodaydory_bronzepetrel as b


class Filter(unittest.TestCase):
    def test_rates(self):
        d = b.change(b.start())
        self.assertEqual(len(d), 12)
        self.assertEqual(sum(v for (s, j), v in d.items() if s[0]), b.Q(1, 2))
        self.assertEqual(list(b.branch((0, (2, 1, 0, 0))))[1][1], b.Q(2, 5))
        self.assertEqual(sum(b.short([1, 0, 1, 1]).values()), 1)
