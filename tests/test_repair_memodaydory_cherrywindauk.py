import unittest

import numpy as np
import rtm_repair_memodaydory_cherrywindauk as own
import rtm_repair_memodaydory_cobaltpondlark as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 340166001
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
        self.assertEqual(z["scores"]["no_relation"], z["scores"]["newcalc"])
        self.assertEqual(z["scores"]["recent"], z["scores"]["group_mode"])
        self.assertEqual(z["scores"]["memory"], z["scores"]["direct"])

    def test_control(self):
        v = (0.4 + 0.2 * np.sin(np.arange(36))).reshape(2, 9, 2)
        for n in range(5):
            u = (1 + np.sin(np.arange(144) + n * 0.13)).reshape(9, 2, 2, 4)
            u[..., n:] = 0
            y = own.conditional(
                (1.2 + np.cos(np.arange(80) + n * 0.3)).reshape(2, 4, 10)
            )
            F = own.scores(u, y, v)
            J = u[..., None] * y[None, :, None]
            X, _, _ = own.candidates(
                own.torch.from_numpy(J[None]), own.torch.from_numpy(v[None])
            )
            self.assertLess(np.abs(F[..., :4] - X.numpy()[0, ..., :4]).max(), 1e-12)
            if n:
                self.assertLess(np.abs(F - X.numpy()[0]).max(), 1e-12)
            self.assertLess(
                abs(own.scores(u, y, v + 1)[..., 2] - F[..., 2]).max(), 1e-12
            )
            self.assertTrue(
                (own.best(F[..., 0]) == own.ordered(X[..., 0])[0].numpy()).all()
            )
        self.assertEqual(own.best(np.zeros(8)), 3)
