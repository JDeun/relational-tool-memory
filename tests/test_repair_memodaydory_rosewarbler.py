import unittest

import rtm_repair_memodaydory_rosewarbler as t


class Volume(unittest.TestCase):
    def test_exchange(self):
        self.assertEqual(t.det([[0, 1, 0], [1, 0, 0], [0, 0, 1]]), -1)
