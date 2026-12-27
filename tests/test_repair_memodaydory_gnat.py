import unittest

import rtm_repair_memodaydory_gnat as z


class Minimal(unittest.TestCase):
    def test_swap(self):
        got = z.elimination([[0, 3], [2, 1]])
        self.assertEqual(got["determinant"], "-6")

    def test_defect(self):
        self.assertEqual(z.elimination([[0, 1], [0, 1]])["rank"], 1)

    def test_static(self):
        b = z.Q(1, 3)
        expected = [((1 - b) ** i + (1 + b) ** i) / 2 for i in range(6)]
        self.assertEqual(z.sequence((z.Q(0),), b, 6), expected)

    def test_independent(self):
        self.assertEqual(z.sequence((z.Q(1, 2),), z.B, 6), [1] * 6)
