import unittest

import rtm_repair_memodaydory_mistletoe as t


class Fixed(unittest.TestCase):
    def test_behavior(self):
        self.assertEqual(t.audit(t.m.MIX, 1, 1)["actions"], 0)
        self.assertEqual(t.trial(t.m.FIRM, 0, 2)["best"], 1)
