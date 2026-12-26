import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_cerium as c


class Cerium(unittest.TestCase):
    def test_raw(self):
        self.assertEqual(c.raw(1)[(-1, 1)], Q(1, 4))
        self.assertEqual(c.raw(-1), c.raw(1))

    def test_no_request(self):
        self.assertEqual(c.terminals(0, -1, -1, 1), {(0, None, -1, -1): 1})
        self.assertEqual(c.error(0), Q(1, 2))
        self.assertEqual(c.calls(0), 0)

    def test_live_second(self):
        law = c.terminals(2, 1, 1, 1)
        self.assertEqual(law[1, (1, -1), 1, -1], Q(1, 4))
        self.assertEqual(law[2, (-1, -1), 1, 1], Q(1, 8))

    def test_choose(self):
        self.assertEqual(c.select(-1, -1, 1), 1)
        self.assertEqual(c.select(-1, 1, -1), 0)
        self.assertEqual(c.select(-1, -1, -1), 0)

    def test_budget(self):
        self.assertEqual(c.error(3), Q(1, 16))
        self.assertEqual(c.calls(3), Q(7, 4))
        with self.assertRaises(ValueError):
            c.calls(-1)
