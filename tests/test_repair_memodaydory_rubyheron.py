import unittest

import numpy as np
import rtm_repair_memodaydory_rubyheron as r


class Rank(unittest.TestCase):
    def test_ties(self):
        a = np.array([0, 0, 1, 3])
        self.assertAlmostEqual(r.corr(a, -a), -1)
        self.assertIsNone(r.corr(a, a * 0))
        self.assertEqual(r.rank(a).tolist(), [1.0, 1.0, 2.5, 3.5])
