import unittest

import numpy as np
import rtm_repair_memodaydory_citrinejay as c


class Device(unittest.TestCase):
    def test_action(self):
        for d in (1, 2, 3):
            a = c.execute(d, 1, -1, 1, -1)
            self.assertEqual(a.tolist(), [-1, {1: 1, 2: 1, 3: -1}[d]])
            b = c.execute(d, 1, -1, 2, 1)
            self.assertEqual(b.tolist(), [{1: 1, 2: -1, 3: 1}[d], 1])

    def test_cutoff(self):
        w = c.draw(np.random.default_rng(988731), 24)
        for i in range(9):
            row = c.record(w, cut=i)
            self.assertFalse((row.arrived > i).any())
            self.assertFalse(row.left[:, i:].any())
            self.assertFalse(row.right[:, i:].any())
            self.assertTrue(np.all(row.action[:, i:] == -1))
        c.audit(w)
