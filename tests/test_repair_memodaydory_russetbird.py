import unittest

import rtm_repair_memodaydory_russetbird as r


class Rank(unittest.TestCase):
    def test_rank(self):
        self.assertEqual(r.rank([[1, 2, 3], [0, 1, 2], [1, 3, 5]]), 2)
