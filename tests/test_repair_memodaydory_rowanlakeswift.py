import unittest

import numpy as np
import rtm_repair_memodaydory_rowanlakeswift as m


class TestSupport(unittest.TestCase):
    def test_ridge(self):
        seed = 204956001
        R, _F, M, _, ask, _ = m.c.b.circuit(seed, 2)
        obs = m.u.collect(seed, R, ask)
        X, r, y = obs
        data = m.net.design(X) * m.u.p.context(R)[1][r, None]
        for side, (e, l, h) in enumerate(m.paired(R, M, obs)):
            mask = M[r, 2] == side
            for j in (0, 47, 860):
                z = data[mask][:, [m.I[j], m.J[j]]]
                fit = np.linalg.solve(z.T @ z + 3 * np.eye(2), z.T @ y[mask])
                np.testing.assert_allclose(fit, [l[2, j], h[2, j]], atol=1.0e-12)
                gain = (
                    (y[mask] @ y[mask])
                    - np.square(y[mask] - z @ fit).sum()
                    - 3 * (fit @ fit)
                )
                self.assertAlmostEqual(gain, e[2, j], places=10)

    def test_trial(self):
        seed = 204956013
        state = m.c.b.train(seed)
        trained = m.a.c.fit(seed + 50)
        for k in (1, 2, 7):
            v = m.trial(seed + 100 * k, k, trained, 40, state)
            self.assertEqual(v["info"]["safefrozen"][3], 0)
