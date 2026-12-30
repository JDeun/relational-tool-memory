import unittest

import numpy as np
import rtm_repair_memodaydory_flintbeachwren as x


class Gates(unittest.TestCase):
    def test_partial(self):
        s = 209356001
        R, F, M, _, ask, _ = x.core.circuit0(s, 2)
        obs = x.core.acquire(s, R, F, M, ask, 2, "uniform")[0]
        mat = x.Features(R, M, obs, True)
        f = x.Features(R, M, obs)
        tape = []
        prior = 3, np.array([5, 17])
        x.fit(f, prior, "four", tape)
        y = obs[2]

        def value(ids):
            X = mat.mat[:, ids]
            b = np.linalg.solve(X.T @ X + 3 * np.eye(len(ids)), X.T @ y)
            return b @ (X.T @ y)

        for ids, r, den, _ in tape:
            current = value(ids)
            ref = [value(ids + [i]) - current for i in range(1554) if i not in ids]
            np.testing.assert_allclose(
                ref, np.delete(r * r / den, ids), atol=1.0e-10, rtol=0.0
            )

    def test_skip(self):
        p = x.prior_mass((4, np.array([1, 2])), "memory")
        self.assertAlmostEqual(p.sum(), 1.0)
        self.assertTrue((p > 0.0).all())
        self.assertEqual(p.argmax(), 4 * 42 + 1)

    def test_inputs(self):
        s = 209356002
        train = x.core.a.c.fit(s + 50)
        for k in (0, 4, 7):
            r = x.trial(s + 100 * k, k, train, x.core.sensor.learn(s), 56)
            self.assertEqual(r["info"]["vsuniform"][:2], [384, 384])
            self.assertEqual(len(r["info"]["unseen"]), 32)
