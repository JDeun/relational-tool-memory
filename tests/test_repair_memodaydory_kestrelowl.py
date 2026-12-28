import unittest

import rtm_repair_memodaydory_kestrelowl as t


class Cases(unittest.TestCase):
    def test_restore(self):
        for u in t.SIG:
            for r in t.SIG:
                self.assertEqual(t.run(4, 1, u, r, 3, 1), (-u, u))
                self.assertEqual(t.run(4, 1, u, r, 0, 1), (u, r * u))
