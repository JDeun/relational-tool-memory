import unittest

import numpy as np
import rtm_repair_memodaydory_bronzekite as t


class Path(unittest.TestCase):
    def test_local(self):
        h = np.ones((8, 4), int)
        tree = t.Tree(h)
        old = tree.log.copy()
        tree.edit(1, 0, 1)
        self.assertTrue(np.array_equal(tree.log[:, 0], old[:, 0]))
        self.assertTrue(np.array_equal(tree.log[3], old[3]))
        h[1] = [0, 2, 1, 1]
        self.assertEqual(t.snapshot(tree)[0], t.snapshot(t.Tree(h))[0])

    def test_repeat(self):
        t.trial(np.random.default_rng(88104), None, 4)
