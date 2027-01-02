import unittest

import numpy as np
import rtm_repair_memodaydory_cobaltpondlark as r
import rtm_repair_memodaydory_smallwoodhawk as own


class Check(unittest.TestCase):
    def test_service(self):
        first = 330566001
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
        z = own.run(*args, allow=lambda t, _: t == 5)
        f = z["audit"]["features"]
        np.testing.assert_allclose(np.array(f["zero"])[:, 6], 0)
        self.assertEqual(set(f), set(r.PICKS))
        self.assertEqual(z["scores"]["memory"], z["scores"]["direct"])

    def test_control(self):
        p = np.array([0.35, 0.65])
        rows = np.array([[0.6, 0.3, 0.1], [0.1, 0.5, 0.4]])
        v = ((rows - p @ rows) ** 2 * p[:, None]).sum()
        self.assertAlmostEqual(v, own.variation(p, rows))
        self.assertEqual(own.variation([1, 0], rows), 0)
