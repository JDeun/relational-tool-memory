import unittest

import rtm_repair_memodaydory_stoneplover as a


class Select(unittest.TestCase):
    def test_early(self):
        self.assertEqual(a.trial(1, 1)["arms"]["cause"]["policy"]["cause"], a.Q(43, 64))

    def test_fixed(self):
        self.assertEqual(a.fixed(a.m.START, "NNN"), a.plan(a.m.START, 3, 0, "write"))
