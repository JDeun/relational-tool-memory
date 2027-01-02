import unittest

import rtm_repair_memodaydory_gallium as g


class Gallium(unittest.TestCase):
    def test_reference(self):
        self.assertEqual(g.agree(-1, 1, "J"), g.Q(25, 32))

    def test_tool(self):
        self.assertEqual(g.agree(1, 1, "T"), g.Q(173, 256))

    def test_confusion(self):
        self.assertEqual(g.raw(-1, 1, "T"), g.raw(1, -1, "T"))

    def test_pair(self):
        self.assertEqual(g.raw(1, 1, "J")[-1, 1], g.Q(7, 64))
