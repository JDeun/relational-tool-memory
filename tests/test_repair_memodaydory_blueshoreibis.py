import unittest

import numpy as np
import rtm_repair_memodaydory_blueshoreibis as own
import rtm_repair_memodaydory_cobaltpondlark as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 340766001
        coef = r.model.m.fit(first + 50000, 1)[1]
        models, curves = own.train(first + 60000, coef, 1)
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
        self.assertEqual(set(curves["point"]), {"rel", "mass"})
        self.assertEqual(z["scores"]["memory"], z["scores"]["direct"])

    def test_control(self):
        d = np.zeros(8)
        d[6] = 5e-9
        self.assertEqual(own.select(d), 3)
        d[6] = 2e-7
        self.assertEqual(own.select(d), 6)
        Q = own.torch.arange(2 * 2 * 8 * 9 * 10, dtype=own.torch.float64).reshape(
            1, 2, 2, 8, 9, 10
        )
        total = own.torch.ones(1, 2, 2)
        changes = own.alternatives(total, Q)
        for h in range(32):
            for j in range(4):
                k = h % 8 if h // 8 == j else 3
                self.assertTrue(
                    own.torch.equal(
                        changes[0, h, :, j // 2, :, j % 2], Q[0, j // 2, j % 2, k]
                    )
                )
        f = np.cos(np.arange(160)).reshape(2, 2, 8, 5)
        w = np.array([1.0, -1.0, 3.0, -2.0, 0.1])
        mass = np.array([[0.5, 0.1], [0.3, 0.1]])
        T = own.torch.from_numpy
        for key in ("local_rel", "local_mass"):
            idx = own.choose(key, w, f, mass)
            ref = own.decide(key, T(w), T(f[None]), T(mass[None]))
            self.assertTrue((idx == ref.numpy()[0]).all())
