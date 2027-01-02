import unittest

import rtm_repair_memodaydory_polenta as p


class TestTable(unittest.TestCase):
    def test_repeat(self):
        t = p.compile_rows([[1, 1, 0], [1, 1, 0], [0, 1, 0]])
        self.assertEqual(t[0], bytes((0, 0, 1)))
        self.assertEqual(p.lookup(t, 1, 2), (0, 2))
        self.assertEqual(p.lookup(t, 2, 1), (1, 2))

    def test_choice(self):
        self.assertEqual(p.decode(p.decision(1, [0, 3])), [1, [0, 3]])
        with self.assertRaises(ValueError):
            p.decision(1, [3])

    def test_corners(self):
        self.assertEqual(p.audit([[1, 2], [3, 2]], True, b"")["updates_checked"], 8)
