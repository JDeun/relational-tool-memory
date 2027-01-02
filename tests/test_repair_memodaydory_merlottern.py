import unittest

import rtm_repair_memodaydory_merlottern as x


class Temperature(unittest.TestCase):
    def test_criteria(self):
        grid = [(64, 20, 3.0), (16, 21, -1.0), (4, 21, 2.0), (1, 20, 0.0)]
        self.assertEqual(x.select(grid, 1), 4)
        self.assertEqual(x.select(grid, 2), 64)
