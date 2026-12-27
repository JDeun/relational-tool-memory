import unittest

import rtm_repair_memodaydory_duskyfinch as d


class Bits(unittest.TestCase):
    def test_first(self):
        self.assertEqual(d.lower(d.o.PERMS), 8)
        self.assertEqual(d.tree(d.o.PERMS[:2]), (1, 2))
