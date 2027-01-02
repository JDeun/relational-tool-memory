import unittest

import rtm_repair_memodaydory_redtailedjay as m


class Field(unittest.TestCase):
    def test_small(self):
        for n, k, c in [(1, "hold", 16), (2, "verify", 31), (3, "diagnose", 43)]:
            x = m.row(m.Q(0), n)
            self.assertEqual((x["first"], m.Q(x["full"])), (k, m.Q(c + n, 64)))

    def test_expired(self):
        self.assertEqual(m.row(m.Q(1), 5)["first"], "hold")

    def test_threshold(self):
        self.assertEqual(m.terminal((m.Q(2, 3), 0, m.Q(1, 3))), "hold")
