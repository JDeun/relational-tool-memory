import unittest

import numpy as np
import rtm_repair_memodaydory_mistyparkauk as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 328366001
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
        self.assertLess(
            max(r.a.verify([[z]], models, r.routes(), r.forward).values()), 1e-10
        )

    def test_balance(self):
        v = np.stack([r.plan(8, j).numpy() for j in range(24)])
        for i in range(8):
            for d in (1, 3, 6):
                for g in (-1, 1):
                    self.assertEqual(
                        int((((v[:, i] == 0).sum(1) == d) & (v[:, i, 10] == g)).sum()),
                        2,
                    )
