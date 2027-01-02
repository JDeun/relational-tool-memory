import unittest

import numpy as np
import rtm_repair_memodaydory_cobaltpondlark as r
import rtm_repair_memodaydory_rainforkskua as own


class Check(unittest.TestCase):
    def test_service(self):
        first = 340966001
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
        self.assertLess(curves["joint_error"], 1e-10)
        self.assertEqual(set(curves["cycle"]), {"rel", "mass"})
        self.assertEqual(z["scores"]["memory"], z["scores"]["direct"])

    def test_control(self):
        T = own.torch
        p = T.arange(1, 33, dtype=T.float64).reshape(1, 4, 8)
        p = p / p.sum(-1, keepdim=True)
        idx = own.ACTIONS
        raw = idx @ T.tensor([512, 64, 8, 1])
        self.assertTrue(T.equal(raw, T.arange(4096)))
        prob = p[0, T.arange(4), idx].prod(-1)
        cost = raw.double().cos()
        self.assertLess(
            abs(own.expected(cost[None], p).item() - (prob @ cost).item()), 1e-12
        )
        # Validate every combination on a separate nonuniform synthetic tensor.
        u = T.arange(144, dtype=T.float64).reshape(9, 2, 2, 4).cos() + 1.2
        u = u / u.sum()
        y = T.arange(80, dtype=T.float64).reshape(2, 4, 10).sin() + 1.4
        y = y / y.sum(-1, keepdim=True)
        J = u[..., None] * y[None, :, None]
        _, mass, Q = own.base.candidates(J[None], T.ones(1, 2, 9, 2, dtype=u.dtype))
        e = T.ones(1, 24, 41, dtype=u.dtype)
        obs = T.arange(800, dtype=u.dtype).sin().reshape(1, 20, 2, 10, 2) * 0.4 + 0.5
        masks = T.arange(200).reshape(1, 20, 10) % 2 == 1
        tabs = T.eye(4, dtype=u.dtype)[T.arange(400).reshape(1, 20, 20) % 4]
        data = (obs[:, 0], e, None, obs, masks, tabs, None, None, None)
        core = np.cos(np.arange(7))
        y = own.forecast(data, core, 0, mass, Q)
        for j in range(0, 4096, 128):
            ref = own.direct(data, core, 0, mass, Q, T.arange(j, j + 128))
            self.assertLess((y[:, j : j + 128] - ref).abs().max().item(), 1e-10)
