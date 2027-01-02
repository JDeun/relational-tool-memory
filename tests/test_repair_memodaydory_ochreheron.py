import unittest

import numpy as np
import rtm_repair_memodaydory_ochreheron as r


class Sets(unittest.TestCase):
    def test_exact(self):
        self.assertEqual(r.exact()[1:], (4, 3))
        self.assertEqual(len(set(r.SETS)), 563)
        self.assertEqual(
            np.bincount(r.MASK.sum(1).astype(int))[:5].tolist(), [1, 11, 55, 165, 330]
        )

    def test_reduce(self):
        self.assertLess(max(r.trial(104799001)), 1e-10)
