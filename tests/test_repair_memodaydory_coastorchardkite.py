import unittest

import numpy as np
import rtm_repair_memodaydory_coastorchardkite as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 306766001
        coef = r.m.fit(first + 50000, 1)[1]
        models, _ = r.train(first + 60000, coef, 1)
        z = r.run(
            first,
            0,
            r.q.u.KINDS[0],
            False,
            coef,
            r.damage(first, 0, r.variant(first, 0, 0)),
            models,
        )
        self.assertEqual(z["scores"]["memory"], z["scores"]["direct"])

    def test_implicit(self):
        p = np.full((2, 10, 2), 0.025)
        b = r.Compact(p, [(0, 0, 0), (0, 1, 1)], np.zeros(3))
        self.assertEqual(b.pre.size + b.w.size, 58)
        self.assertTrue(np.all(b.rates() == 1))
        b.last.append(-1)
        self.assertAlmostEqual(b.rates()[3, 0], -0.24)
        from rtm_repair_memodaydory_willowcoastrobin import rate

        b.scale = 0.64
        for h in (0, 1):
            np.testing.assert_allclose(
                (1 - b.rates()[:3, h]) / 2, [rate(h, e) for e in (1, -1, 0)]
            )
