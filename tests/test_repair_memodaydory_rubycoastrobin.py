import unittest

import numpy as np
import rtm_repair_memodaydory_rubycoastrobin as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 325366001
        coef = r.a.m.fit(first + 50000, 1)[1]
        models, _ = r.train(first + 60000, coef, 1)
        z = r.run(
            first,
            0,
            r.a.q.u.KINDS[0],
            False,
            coef,
            r.a.damage(first, 0, r.a.variant(first, 0, 0)),
            models,
        )
        self.assertEqual(z["scores"]["memory"], z["scores"]["direct"])
        self.assertEqual(z["scores"]["identity"], z["scores"]["doff"])
        self.assertLess(
            max(r.a.verify([[z]], models, r.routes(), r.forward).values()), 1e-10
        )

    def test_contraction(self):
        self.assertEqual(
            r.classify_gains([0, 0.2, 1.0, 0.0, -1.0]),
            ["ignored", "weakened", "strong", "ignored", "reused"],
        )
        h = np.arange(9.0)[:, None] / 10
        w = np.arange(16.0).reshape(4, 4)
        self.assertTrue(np.allclose(h * w.sum(0), np.broadcast_to(h, (9, 4)) @ w))
