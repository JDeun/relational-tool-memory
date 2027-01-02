import unittest

import numpy as np
import rtm_repair_memodaydory_coralsnowrail as a


class Withheld(unittest.TestCase):
    def test_loo(self):
        rng = np.random.default_rng(223956001)
        for n in (1, 2, 17, 32, 64):
            x = rng.integers(0, 2, (n, 6)).astype(bool)
            for k in (0, 1, n // 2, n):
                y = np.arange(n) < k
                p, q = a.leave(x, y)
                for i in range(n):
                    ids = np.arange(n) != i
                    pred, _ = a.predict(x[ids], y[ids], x[~ids])
                    np.testing.assert_allclose(
                        [p[i], q[i]], pred[[0, 2], 0], rtol=0, atol=2e-14
                    )

    def test_empty(self):
        self.assertEqual(a.benefit(np.empty((0, 6), bool), np.array([], bool)), 0.0)

    def test_device(self):
        for i in range(4):
            r = a.device(223956002 + 100 * i, i, i)
            self.assertEqual(len(r[4]), i)
            self.assertGreaterEqual(r[5], r[6])
            self.assertLessEqual(r[7][0][0][0], r[7][1][0][0])
