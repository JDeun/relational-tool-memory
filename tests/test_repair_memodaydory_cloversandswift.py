import unittest

import numpy as np
import rtm_repair_memodaydory_cloversandswift as own
import rtm_repair_memodaydory_cobaltpondlark as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 342966001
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
        self.assertTrue(0 < curves["checks_train"] <= 8)
        self.assertLess(curves["check_joint_error"], 1e-10)
        self.assertEqual(
            set(curves["history"]), {"real", "reverse", "once", "legacy", "marker"}
        )
        self.assertEqual(z["scores"]["memory"], z["scores"]["direct"])

    def test_control(self):
        f = np.cos(np.arange(320) * 0.05).reshape(2, 2, 8, 10)
        w = np.array([0.6, -0.5, 0.2, 0.8, -0.2])
        mass = np.array([[0.4, 0.1], [0.3, 0.2]])
        T = own.torch.from_numpy
        for key in own.FIELDS:
            mode = "fit_" + key
            ref = own.decide(mode, T(w), T(f[None]), T(mass[None]))
            self.assertTrue((own.choose(mode, w, f, mass) == ref.numpy()[0]).all())
        self.assertEqual(own.FIELDS["reverse"][2:], [5, 6, 8])
        self.assertNotIn(2, own.FIELDS["once"])
        self.assertNotIn(3, own.FIELDS["once"])
