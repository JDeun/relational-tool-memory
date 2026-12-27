import unittest

import rtm_repair_memodaydory_tuftedjay as t


class Value(unittest.TestCase):
    def test_mass(self):
        for k in range(3):
            p = t.start(k)
            self.assertEqual(sum(p), 1)
            self.assertEqual(sum(sum(t.step(p, 0, b)) for b in t.B), 1)

    def test_stop(self):
        self.assertEqual(t.plan(t.start(2), 0), (t.Q(1, 2), -1))
