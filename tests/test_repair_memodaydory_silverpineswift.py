import unittest

import numpy as np
import rtm_repair_memodaydory_silverpineswift as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 326966001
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

    def test_roundtrip(self):
        v = np.arange(20).reshape(10, 2) / 20.0
        mask = np.arange(10) % 2 == 0
        row = (0, 0, 0, v, 0, 0, 1)
        new, flags = r.Top.unpack(r.Top.record(row, mask))
        np.testing.assert_array_equal(r.a.d.like(row, mask), r.a.d.like(new, flags))
        self.assertEqual(new[6], 1)
