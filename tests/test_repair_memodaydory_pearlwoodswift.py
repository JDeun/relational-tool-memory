import unittest

import numpy as np
import rtm_repair_memodaydory_pearlwoodswift as e


class TestRidge(unittest.TestCase):
    def test_omp(self):
        seed = 206156001
        R, F, M, _, ask, _ = e.circuit(seed, 0)
        X, row, y = e.u.collect(seed, R, ask)
        z = e.matrix(X, M[row]) * e.u.p.context(R)[1][row, None]
        take = []
        for ids, w in e.pursuit(z, y):
            losses = []
            for j in range(z.shape[1]):
                if j in take:
                    losses.append(np.inf)
                    continue
                x = z[:, take + [j]]
                a = np.linalg.solve(x.T @ x + 3 * np.eye(x.shape[1]), x.T @ y)
                losses.append(np.square(x @ a - y).sum() + 3 * (a @ a))
            self.assertAlmostEqual(min(losses), losses[ids[-1]], places=9)
            take.append(ids[-1])
            np.testing.assert_allclose(
                e.predict((ids, w), F.reshape(-1, 6), M),
                (e.matrix(F.reshape(-1, 6), M)[:, ids] @ w).clip(-1, 1),
                atol=1.0e-13,
            )

    def test_trial(self):
        z = 206156011
        trained = e.a.c.fit(z + 50)
        for k in (0, 1, 2, 3):
            e.trial(z + 100 * k, k, trained, 40)
