import unittest

import rtm_repair_memodaydory_bluecorvid as b


class Tree(unittest.TestCase):
    def test_count(self):
        self.assertEqual(len(list(b.trees())), 16)

    def test_uniform(self):
        p = dict.fromkeys(b.X, b.Q(1, 16))
        self.assertEqual(b.rebuild(p, next(b.trees())), p)
