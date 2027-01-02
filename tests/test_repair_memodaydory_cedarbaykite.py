import unittest

import numpy as np
import rtm_repair_memodaydory_cedarbaykite as own
import rtm_repair_memodaydory_cobaltpondlark as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 336766001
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
        self.assertEqual(np.shape(z["detail"]["internal"]), (20, 5))
        self.assertEqual(z["scores"]["memory"], z["scores"]["external_trace"])
        self.assertEqual(z["scores"]["disable"][:3], z["scores"]["adjust"][:3])
        errors = r.model.verify([[z]], models, own.PATHS, own.forward)
        self.assertLess(max(errors.values()), 1e-10)
        self.assertEqual(z["scores"]["memory"], z["scores"]["direct"])

    def test_control(self):
        old = np.ones((9, 2, 10, 2)) / 360
        new = old.copy()
        new[..., 1] *= 1.5
        new[..., 0] *= 0.5
        u, v, d = own.direction_of(old, new)
        self.assertEqual(u.shape, (9, 2))
        self.assertAlmostEqual(v, 0.5)
        self.assertAlmostEqual(d, 0.25)
        np.testing.assert_allclose(u[:, 1], 0.75)
        reverse, _, opposite = own.direction_of(old, new[..., ::-1])
        np.testing.assert_allclose(reverse, u[:, ::-1])
        self.assertAlmostEqual(d, -opposite)
        self.assertEqual(own.PATHS["same_blend"], ("mode_gated", "mix", 0.0))
