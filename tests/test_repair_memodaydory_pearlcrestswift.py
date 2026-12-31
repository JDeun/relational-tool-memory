import unittest

import numpy as np
import rtm_repair_memodaydory_cobaltpondlark as r
import rtm_repair_memodaydory_pearlcrestswift as own


class Check(unittest.TestCase):
    def test_service(self):
        first = 340366001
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
        self.assertFalse(np.ptp(z["detail"]["choices"], axis=(1, 2)).any())
        self.assertEqual(set(curves["rank"]), {"rel", "mass"})
        self.assertEqual(z["scores"]["memory"], z["scores"]["direct"])

    def test_control(self):
        f = np.sin(np.arange(160) * 0.31).reshape(2, 2, 8, 5)
        w = np.arange(5) * 0.5 - 1
        mass = np.array([[0.1, 0.6], [0.2, 0.1]])
        T = own.torch.from_numpy
        for key in ("all_rel", "all_mass", "all_transfer", "all_exact"):
            x = own.choose(key, w, f, mass)
            y = own.decide(key, T(w), T(f[None]), T(mass[None]))
            self.assertTrue((x == y[0].numpy()).all())
            self.assertEqual(np.ptp(x), 0)
        z = own.choose("all_rel", np.zeros(5), f, mass)
        self.assertTrue((z == 3).all())
