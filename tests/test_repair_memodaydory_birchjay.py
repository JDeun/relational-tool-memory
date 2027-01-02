import unittest

import rtm_repair_memodaydory_birchjay as t


class Suffix(unittest.TestCase):
    def test_lock(self):
        d, a, p = t.ledger([0, 1, 1, 0])
        self.assertEqual(t.ledger([0, 1, 1, 0], a, 2, p[2])[0], d)
        self.assertNotEqual(t.ledger([0, 1, 0, 0], a, 2, p[2])[0], d)
