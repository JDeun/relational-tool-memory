import unittest

import numpy as np
import rtm_repair_memodaydory_cobaltpondlark as r
import rtm_repair_memodaydory_glassbayibis as own


class Check(unittest.TestCase):
    def test_service(self):
        first = 338366001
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
        self.assertEqual(next(iter(own.PATHS)), "memory")
        z = own.run(*args, allow=lambda t, _: t == 5)
        self.assertEqual(np.shape(z["detail"]["stats"]), (20, 5))
        self.assertEqual(z["scores"]["disable"][:3], z["scores"]["newcalc"][:3])
        errors = r.model.verify([[z]], models, own.PATHS, own.forward)
        self.assertLess(max(errors.values()), 1e-10)
        self.assertEqual(z["scores"]["memory"], z["scores"]["direct"])

    def test_control(self):
        u = np.abs(np.sin(np.arange(72))).reshape(9, 2, 2, 2)
        u[:, 1, 1] = 0
        for ratio in (0.0, 1.0, 0.5, -1.0):
            out = own.intervene(u, ratio)
            self.assertGreaterEqual(out.min(), 0)
            for axis in (0, 3):
                np.testing.assert_allclose(out.sum(axis), u.sum(axis), atol=1e-12)
        v = own.conditional(np.zeros((2, 2, 10)))
        np.testing.assert_allclose(v, 0.1)
