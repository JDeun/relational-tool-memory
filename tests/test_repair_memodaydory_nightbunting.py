import unittest

import rtm_repair_memodaydory_nightbunting as f


class Dimension(unittest.TestCase):
    def test_overlap(self):
        self.assertEqual(f.free(range(4), (0, 4)), [4])

    def test_large(self):
        self.assertEqual(f.free(range(6), (0, 6, 7)), [6, 7])
