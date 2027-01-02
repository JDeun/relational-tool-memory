import unittest

import numpy as np
import rtm_repair_memodaydory_hazelbrookrail as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 329166001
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
        self.assertEqual(z["packed"]["memory_mixed"][0], 1071)

    def test_signed_storage(self):
        from rtm_repair_memodaydory_smallcoastlark import DUMMY, Packed

        p = np.full((2, 10, 2), 1.0 / 40)
        h = Packed(p, [(None, None, 0)] * 4, np.zeros(7), 3)
        mask = np.zeros(10, bool)

        def row(z):
            return (None, None, None, np.full((10, 2), z), None, None, 1)

        np.testing.assert_allclose(h.see(row(1e-13), mask, DUMMY), np.full(4, 0.25))
        self.assertEqual((h.replay, h.tiny), (1, 1))
        with self.assertRaises(ValueError):
            h.see(row(0.0), mask, DUMMY)
        for n in (2, 3):
            v = np.array([-0.5, 0.5, 0.0, 1.0, -1.0])
            np.testing.assert_equal(r.readbytes(r.pack(v, n, True)), v)
