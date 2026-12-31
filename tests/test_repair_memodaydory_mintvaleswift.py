import unittest

import numpy as np
import rtm_repair_memodaydory_cobaltpondlark as r
import rtm_repair_memodaydory_mintvaleswift as own


class Check(unittest.TestCase):
    def test_service(self):
        first = 342166001
        coef = r.model.m.fit(first + 50000, 1)[1]
        models, _curves = own.train(first + 60000, coef, 1)
        args = (
            first,
            0,
            r.q.u.KINDS[0],
            False,
            coef,
            r.model.damage(first, 0, r.model.variant(first, 0, 0)),
            models,
        )
        z = own.run(*args, allow=lambda t, _: t == 5)
        errors = r.model.verify([[z]], models, own.PATHS, own.forward)
        self.assertLess(max(errors.values()), 1e-10)
        self.assertLess(z["detail"]["rename"], 1e-10)

        self.assertEqual(z["scores"]["memory"], z["scores"]["direct"])

    def test_control(self):
        u = np.zeros((9, 2, 2, 4))
        u[:4, 0, 0] = np.eye(4) / 4
        y = np.zeros((2, 4, 10))
        y[:, :, :4] = np.eye(4)
        ell = np.eye(10)[[0, 0]]
        v = np.zeros((2, 9, 2))
        v[:, :4] = np.array([0.1, 0.3, 0.6, 0.8])[:, None]
        for i in range(2):
            f = own.scores(u, y, v, ell, ell)
            if not i:
                old = f.copy()
            self.assertEqual(own.base.best(f[0, 0, :, 3]), (7, 1)[i])
            self.assertEqual(own.base.best(f[0, 0, :, 2]), (7, 1)[i])
            self.assertTrue(np.allclose(f[..., :2], old[..., :2]))
            self.assertTrue(np.isfinite(f).all())
            self.assertTrue((f[:, 1] == 0).all())
            y = y[..., [3, 1, 2, 0, 4, 5, 6, 7, 8, 9]]
        T = own.torch.from_numpy
        u = (1.1 + np.cos(np.arange(144))).reshape(9, 2, 2, 4)
        y = own.conditional((1.2 + np.sin(np.arange(80))).reshape(2, 4, 10))
        prior = y[:, :2] * 0.2
        L = y[:, 2:]
        f = own.scores(u, y, v, *own.evidence(prior, L))
        ref = own.dense(
            T((u[..., None] * y[None, :, None])[None]),
            T(v[None]),
            T(prior[None]),
            T(L[None]),
            [own.GROUP[1], own.GROUP[2]],
            np.arange(9, -1, -1).copy(),
        )[0]
        self.assertLess(abs(f - ref[0].numpy()).max(), 1e-12)
