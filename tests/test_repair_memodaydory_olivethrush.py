import unittest

import numpy as np
import rtm_repair_memodaydory_olivethrush as t


class Tie(unittest.TestCase):
    def test_ties(self):
        x = np.zeros((9, 4), object)
        x[0, 1] = 4
        x[1:, 0] = 1
        self.assertFalse(t.test(x)[0])
        self.assertTrue(t.test(x[:, ::-1])[0])

    def test_vertices(self):
        x = np.random.default_rng(86114).integers(15, size=(9, 4)).astype(object)
        self.assertEqual(len(t.test(x)), 4)
