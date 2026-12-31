import unittest

import numpy as np
import rtm_repair_memodaydory_cobaltpondlark as r
import rtm_repair_memodaydory_plumcreekowl as own


class Check(unittest.TestCase):
    def test_service(self):
        first = 332766001
        coef = r.model.m.fit(first + 50000, 1)[1]
        models, _curves = r.r.train(first + 60000, coef, 1)
        args = (
            first,
            0,
            r.q.u.KINDS[0],
            False,
            coef,
            r.model.damage(first, 0, r.model.variant(first, 0, 0)),
            models,
        )
        info = own.teach(models, first + 90000, coef, 1)
        self.assertTrue(info["rows"] > 0)
        z = own.run(*args, allow=lambda t, _: t == 3)
        self.assertEqual(len(z["actions"]), 8)
        self.assertEqual(z["scores"]["memory"], z["scores"]["direct"])

    def test_control(self):
        F = np.ones((2, 3, 7))
        F[1, 0, :] = 99
        w, s = own.scale_fit(
            F, np.array([1, 2]), np.array([1.0, 1.0]), np.array([True, False])
        )
        np.testing.assert_allclose(w, 0)
        np.testing.assert_allclose(s, 0.02)
