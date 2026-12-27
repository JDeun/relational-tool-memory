import unittest

import rtm_repair_memodaydory_stonepartridge as s


class Missing(unittest.TestCase):
    def test_fixed(self):
        p = s.d.Plan(n=2, schedule=(1,))
        self.assertEqual(len(s.possible(p, [(1, 0), (1, 0)])), 2)
        self.assertEqual(len(s.possible(p, [(1, 1), (1, 0)])), 1)

    def test_natural(self):
        p = s.d.Plan(n=4)
        self.assertEqual(s.summary(p, None)["all"], "1")
