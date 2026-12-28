import unittest

import rtm_repair_memodaydory_coastlark as t


class Wire(unittest.TestCase):
    def test_policy(self):
        for p in t.P:
            self.assertEqual(t.value(p, p)[1], t.g.risk((0, 1, None), t.g.R)[2])
        self.assertLess(t.value(t.P[1], t.P[0])[1], t.value(t.P[0], t.P[0])[1])
