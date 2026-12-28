import unittest

import rtm_repair_memodaydory_siltvireo as s


class Ledger(unittest.TestCase):
    def test_held(self):
        self.assertEqual(s.read(s.fixed(1, 1), -1, -1), -1)
        self.assertEqual(s.read(s.fixed(1, -1), -1, -1), 0)
