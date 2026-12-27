import unittest

import rtm_repair_memodaydory_skylarkbird as d


class Future(unittest.TestCase):
    def test_rotated(self):
        self.assertEqual(d.costs((7, 1, 1, 1))["both"], ["1", "7/4"])
