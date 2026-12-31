import unittest

import numpy as np
import rtm_repair_memodaydory_heathduneauk as h


class Cross(unittest.TestCase):
    def test_random(self):
        rng = np.random.default_rng(262166001)
        for _ in range(30):
            mat = rng.random((2, 4))
            p = rng.dirichlet([2, 2])
            pool = np.eye(8)[rng.integers(8, size=8)]
            self.assertEqual(h.g.pick(mat, p, pool), h.pooled(mat, pool, p))

    def test_disjoint(self):
        pool = np.eye(8)
        self.assertFalse(h.collision(pool).any())
        mat = np.arange(1, 9).reshape(2, 4) / 36
        p = np.array([0.8, 0.2])
        self.assertEqual(h.e.d.b.late(mat, pool, p), h.pooled(mat, pool, p))
