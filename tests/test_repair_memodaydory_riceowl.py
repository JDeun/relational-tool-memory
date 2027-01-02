import unittest

import numpy as np
import rtm_repair_memodaydory_riceowl as t


class Contrast(unittest.TestCase):
    def test_exact(self):
        self.assertEqual(t.verify(), 64)

    def test_mixed(self):
        self.assertEqual(t.mixture(np.zeros(2048)), 0)
        self.assertEqual(t.mixture(-np.ones(2048)), 0)
        v = np.ones(100)
        n = t.mixture(v)
        self.assertGreater(n, 1)
        self.assertEqual(t.mixture(v[: n - 1]), 0)
        self.assertEqual(t.mixture(v[:n]), n)
