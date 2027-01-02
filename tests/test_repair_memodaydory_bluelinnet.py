import unittest

import rtm_repair_memodaydory_bluelinnet as t


class Query(unittest.TestCase):
    def test_minimax(self):
        self.assertEqual(t.tree(15, [3, 5, 7]), 2)
        self.assertEqual(t.tree(15, [1, 2, 4, 8]), 3)
        self.assertEqual(t.best(4)["rivals"], 15)
        self.assertEqual(len(t.best(4)["fixed"]), 3)
