import unittest

import numpy as np
import rtm_repair_memodaydory_fernrail as t


class Location(unittest.TestCase):
    def test_sums(self):
        rng = np.random.default_rng(8311181)
        for n in (5, 8):
            t.case(rng, n)
            clean, label = t.packet(rng, (n, 0.3, 0.4))
            p, _ = t.infer(clean)
            for j in range(1, 9):
                z, _ = t.infer(t.edit(clean, j))
                self.assertTrue(np.array_equal(p[:, 0], z[:, j]))
                self.assertTrue((z[:, j, label] > 0).all())

    def test_single(self):
        a, b = t.fold(np.array([[5]]), np.array([3]), np.array([[0, 1, 2, 3]]))
        self.assertEqual(a.sum(), 5)
        self.assertEqual(b.sum(), 0)
