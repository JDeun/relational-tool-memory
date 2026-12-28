import unittest

import rtm_repair_memodaydory_snowprion as t


class DP(unittest.TestCase):
    def test_conservation(self):
        p = t.law(t.RATES, 4)
        for k in range(5):
            self.assertEqual(sum(sum(v) for s, v in p.items() if len(s) == k), 1)
        fixed, v = t.policy(p, n=4)
        self.assertEqual(fixed[-1], v[0][0])

    def test_flat(self):
        p = t.law((t.Q(1, 2),), 3)
        fixed, v = t.policy(p, n=3)
        self.assertEqual(len(set(fixed)), 1)
        self.assertTrue(all(x[1] == 0 for x in v))
