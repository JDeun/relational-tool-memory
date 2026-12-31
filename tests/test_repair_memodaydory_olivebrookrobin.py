import unittest

import numpy as np
import rtm_repair_memodaydory_cobaltpondlark as r
import rtm_repair_memodaydory_olivebrookrobin as own


class Check(unittest.TestCase):
    def test_service(self):
        first = 336566001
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
        new[0, :, 0] *= 1.5
        new[0, :, 1] *= 0.5
        u, _v, d = own.direction_of(old, new)
        self.assertEqual(d.shape, (1, 10))
        self.assertGreater(d[0, 0], 0)
        self.assertEqual(own.PATHS["same_blend"], ("shared_gated", "mix", 0.0))
        np.testing.assert_allclose(own.shift(d).sum(-1), d.sum(-1), atol=1e-12)
        for x in (d, d + np.arange(9)[:, None]):
            w = np.exp(x)
            y = w / (u * w).sum(-1, keepdims=True)
            np.testing.assert_allclose((y * u).sum(-1), 1.0)
            np.testing.assert_allclose(
                y, np.exp(d) / (u * np.exp(d)).sum(-1, keepdims=True)
            )
