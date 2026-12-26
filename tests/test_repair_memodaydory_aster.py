import unittest

import rtm_repair_memodaydory_aster as a


class TestDraw(unittest.TestCase):
    def test_law(self):
        coords = [a.g.PAIRS[k] for k in a.table((4, 0, 3))]
        self.assertEqual(sum(x for x, y in coords), 16)
        self.assertEqual(sum(x * y for x, y in coords), 12)

    def test_masks(self):
        self.assertEqual(a.schedule((2, 1, 0, 2)), (0, 0, 1, 3, 3))
        self.assertEqual(a.event((0,) * 128, (1, -1), 15), (0, 1, 3, 3))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            a.table((40, 0, 0))
