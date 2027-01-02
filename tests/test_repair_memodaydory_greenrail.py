import unittest

import numpy as np
import rtm_repair_memodaydory_greenrail as t


class Revision(unittest.TestCase):
    def test_conflict(self):
        a = np.full((32, 12), -1)
        a[3, 4] = 1
        tree = t.Tree(a == 1, a)
        self.assertEqual(tree.edit(3, 4, 1, 1, 0), 5)
        self.assertEqual(tree.edit(3, 4, 1, 1, 0), 0)
        for row in [(3, 5, 1, 1, 0), (3, 4, 1, 0, 1), (3, 4, 3, 0, 1)]:
            with self.assertRaises(ValueError):
                tree.edit(*row)
        self.assertTrue(np.allclose(tree.state(), t.direct(tree)))

    def test_all(self):
        self.assertEqual(len(t.trial(np.random.default_rng(821517), t.t.LAWS[0])), 8)
