import unittest

from rtm_repair_memodaydory_treerunner import F, achieved, grid, invert


class Hand(unittest.TestCase):
    def test_small(self):
        self.assertEqual(len(grid(1)), 3)
        self.assertEqual(achieved((1, 0, 0), (0, 1, 0)), (1, 0, 0, 0, 1, 0))
        self.assertEqual(invert((F(1, 2), F(1, 2), F(0))), (1, 0, 0))
