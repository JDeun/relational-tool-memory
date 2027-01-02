import unittest

import numpy as np
import rtm_repair_memodaydory_woodmerlin as t


class Policies(unittest.TestCase):
    def test_exact(self):
        rng = np.random.default_rng(87112)
        m = rng.random((64, 8))
        m /= m.sum()
        tab = t.tables(m[None])

        def v(i, a, j):
            return sum(
                m[(t.c.READ[:, i] == a) & (t.c.READ[:, j] == b), :4].sum(0).max()
                for b in range(2)
            )

        goal = max(
            sum(max(v(i, a, j) for j in range(6) if j != i) for a in range(2))
            for i in range(6)
        )
        f, k, x = t.optimize(tab, "pair", 2)
        self.assertAlmostEqual(goal, x[0])
        self.assertTrue((f[:, None] != k).all())

    def test_subset(self):
        a = np.arange(64)
        mask = t.outcome((a % 6, np.tile([1, 4], (64, 1)), None), a)
        self.assertTrue(np.diag(mask).all())
