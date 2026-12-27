import unittest

import rtm_repair_memodaydory_junglecrow as j


class Cases(unittest.TestCase):
    def test_mask(self):
        self.assertEqual(j.visible(0, (0, 1, 1)), (0, 1))
        self.assertEqual(sum(map(j.probability, j.MASKS)), 1)
        self.assertEqual(j.exact(j.ALL, (0,) * 5), (0, 0))
