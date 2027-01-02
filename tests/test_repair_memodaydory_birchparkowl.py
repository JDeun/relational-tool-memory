import unittest

import numpy as np
import rtm_repair_memodaydory_birchparkowl as own
import rtm_repair_memodaydory_cobaltpondlark as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 342566001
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
        self.assertLess(z["detail"]["rename"], 1e-10)
        self.assertLess(curves["joint_error"], 1e-10)
        self.assertEqual(set(curves["wire"]), {"real", "reverse", "legacy", "marker"})
        self.assertEqual(z["scores"]["memory"], z["scores"]["direct"])

    def test_control(self):
        f = np.sin(np.arange(320) * 0.04).reshape(2, 2, 8, 10)
        w = np.array([-0.1, 0.3, -0.7, 0.2, 0.5])
        mass = np.array([[0.07, 0.3], [0.08, 0.55]])
        T = own.torch.from_numpy
        for mode in own.FIELDS:
            key = "fit_" + mode
            idx = own.choose(key, w, f, mass)
            ref = own.decide(key, T(w), T(f[None]), T(mass[None]))
            self.assertTrue((idx == ref.numpy()[0]).all())
            self.assertTrue((own.choose(key, 0 * w, f, mass) == 3).all())
        original = f.copy()
        own.temper(f, np.array([1e-16, 1.0]))
        self.assertTrue((f[0, ..., 4] == original[0, ..., 0]).all())
        self.assertTrue((f[1, ..., 4] == original[1, ..., 4]).all())
        self.assertEqual(set(own.FIELDS["plain"]), {0, 1})
