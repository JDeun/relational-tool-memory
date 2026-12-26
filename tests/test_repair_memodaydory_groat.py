import unittest

import rtm_repair_memodaydory_groat as g


class TestBound(unittest.TestCase):
    def test_constant(self):
        report = g.audit([b"aa", b"aa"])
        self.assertEqual(report["displacements"], 4)
        self.assertEqual(report["subset"], 1)

    def test_corner(self):
        report = g.audit([b"ab", b"cd"])
        self.assertEqual(report["failed"], [])
        self.assertEqual(report["subset"], 4)

    def test_negative(self):
        rows = [b"ab", b"bc"]
        self.assertIsNone(g.witness(rows, 1, -1))
        self.assertEqual(g.witness(rows, 1, 1), (0, 0))
