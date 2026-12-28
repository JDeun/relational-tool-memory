import unittest

import rtm_repair_memodaydory_foresttern as m


class Pair(unittest.TestCase):
    def test_both(self):
        self.assertEqual(m.evaluate(0, "pair", "pair"), m.evaluate(1, "pair", "pair"))
        for t in m.T:
            self.assertEqual(sum(m.channels(t).values()), 1)

    def test_null(self):
        self.assertEqual(m.evaluate(0, "A", "A")[-1], m.Q(1, 2))
