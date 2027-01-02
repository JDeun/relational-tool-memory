import unittest

import numpy as np
import rtm_repair_memodaydory_stonecragjay as b


class Forms(unittest.TestCase):
    def test_forms(self):
        rng = np.random.default_rng(262366001)
        for i in range(3):
            q = b.query(rng, 0, i)
            self.assertEqual(i, b.kind(q))
            for mode in (0, 1):
                self.assertEqual(
                    b.z.pair(q, mode),
                    tuple(b.z.Clock.run(q, (j, mode)) for j in range(2)),
                )

    def test_pure(self):
        rng = np.random.default_rng(np.random.SeedSequence(262366001, spawn_key=(1, 1)))
        for _ in range(50):
            mat = rng.random((2, 4))
            p = rng.dirichlet([3, 3])
            pool = np.eye(8)[rng.permutation(8)]
            self.assertEqual(b.e.d.b.late(mat, pool, p), b.h.pooled(mat, pool, p))
