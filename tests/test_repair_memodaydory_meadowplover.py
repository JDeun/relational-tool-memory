import unittest

import numpy as np
import rtm_repair_memodaydory_meadowplover as x


class Shared(unittest.TestCase):
    def test_separation(self):
        p = np.array([0.5, 0.5])
        row = np.array([[1.5, 0.5]] * 2)
        self.assertAlmostEqual(np.exp(x.logz(p, row)), 1.25)
        self.assertAlmostEqual((row @ p).prod(), 1.0)

    def test_order(self):
        p = np.array([0.4, 0.1, 0.5])
        L = np.array([[0.8, 0.2, 1.0], [1.1, 0.7, 2.0]])
        B = L * np.array([[0.9, 1.3, 1.0], [0.7, 1.1, 0.8]])
        self.assertLess(max(x.inspect(p, L, B, [1, 0])[0]), 1.0e-12)
