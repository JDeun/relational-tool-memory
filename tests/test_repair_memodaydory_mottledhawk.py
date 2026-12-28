import unittest

import rtm_repair_memodaydory_mottledhawk as m


class Bound(unittest.TestCase):
    def test_constant(self):
        self.assertEqual(m.boundary([True] * 32), {0})
        self.assertEqual(m.boundary([False] * 32), {31})

    def test_clause(self):
        self.assertEqual(m.boundary(m.t.table((1,))), {1, 30})
