import unittest

import rtm_repair_memodaydory_cedartern as t


class Panel(unittest.TestCase):
    def test_actions(self):
        self.assertTrue(t.distinct(t.PANEL))
        self.assertFalse(t.distinct(tuple(i for i in t.U if i != 2)))
        self.assertEqual(t.signal(t.B, 2), 1)
        self.assertEqual(t.signal(t.W, 2), 0)
