import unittest

import numpy as np
import rtm_repair_memodaydory_cobaltpondlark as r
import rtm_repair_memodaydory_peachridgeibis as own


class Check(unittest.TestCase):
    def test_service(self):
        first = 342766001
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
        self.assertEqual(z["pivot"], 5)
        self.assertEqual(z["scores"]["hist_flat"], z["scores"]["natural"])
        self.assertTrue(0 <= z["detail"]["recheck_strength"] <= 4 + 1e-10)
        self.assertEqual(z["scores"]["memory"], z["scores"]["direct"])

    def test_control(self):
        u = (1.2 + np.sin(np.arange(144) * 0.5)).reshape(9, 2, 2, 4)
        y = own.conditional((1.1 + np.cos(np.arange(80) * 0.3)).reshape(2, 4, 10))
        v = np.sin(np.arange(36) * 0.2).reshape(2, 9, 2)
        T = own.torch.from_numpy
        J = u[..., None] * y[None, :, None]
        for trace in (np.zeros((2, 10)), np.eye(10)[[2, 3]]):
            profile = own.wire.move(trace)
            self.assertTrue(np.allclose(profile.sum(1), trace.sum(1)))
            f = own.wire.scores(u, y, v, profile, trace)
            ref = own.dense(
                T(J[None]),
                T(v[None]),
                T(profile[None]),
                T(trace[None]),
                np.arange(9, -1, -1).copy(),
            )[0]
            self.assertLess(abs(f - ref[0].numpy()).max(), 1e-12)
            if not trace.any():
                self.assertTrue(np.allclose(f[..., 0], f[..., 2]))
