import unittest

import numpy as np
import rtm_repair_memodaydory_mistyibis as f


class Flip(unittest.TestCase):
    def test_involution(self):
        for i in range(4):
            v = np.ones(4)
            v[i] = -1
            a = f.world.transport(np.arange(4), v)
            self.assertTrue(np.array_equal(a[a], np.arange(35)))
            self.assertEqual(a[22], 22)
            self.assertGreater(int((a != np.arange(35)).sum()), 0)
