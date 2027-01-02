import unittest

import rtm_repair_memodaydory_swifttern as c


class Charges(unittest.TestCase):
    def test_prefix(self):
        self.assertEqual(c.count(8, 1)["prefix"], 64 + sum(range(1, 9)))
        self.assertEqual(c.count(32, 0)["tree"], 31 * 16 + 8)

    def test_repeat(self):
        self.assertIsNone(c.compare(8)["first_win"]["prefix"])
