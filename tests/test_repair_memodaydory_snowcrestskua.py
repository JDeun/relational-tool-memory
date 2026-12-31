import unittest

import numpy as np
import rtm_repair_memodaydory_cobaltpondlark as r
import rtm_repair_memodaydory_snowcrestskua as own


class Check(unittest.TestCase):
    def test_service(self):
        first = 330366001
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
        z = own.run(*args, allow=lambda t, _: t == 7)
        self.assertTrue(all(0 < f <= 1 + 1e-10 for f in z["audit"]["fraction"]))
        self.assertEqual(
            z["at"]["scores"]["scale_adjust"][:3], z["at"]["scores"]["adjust"][:3]
        )
        self.assertEqual(z["scores"]["memory"], z["scores"]["direct"])

    def test_control(self):
        from types import SimpleNamespace

        p = np.full((9, 2, 10, 2), 1 / 360)
        s = SimpleNamespace(p=p)
        mask = np.arange(10) % 2 == 0

        def sample(mult):
            ev = np.ones((10, 2)) * 0.4 * mult
            return ((None, None, None, ev), mask, (ev, None, None))

        restored, ratio = own.rescale(s, sample(0.25), sample(1))
        self.assertAlmostEqual(ratio, 0.25)
        np.testing.assert_allclose(restored[0][3], 0.4)
