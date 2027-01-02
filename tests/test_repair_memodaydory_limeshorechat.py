import unittest

import numpy as np
import rtm_repair_memodaydory_limeshorechat as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 316366001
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
        self.assertEqual(z["distance"][0][0], 0.0)
        self.assertEqual(z["epochs"]["change"]["n"], 4)

    def test_storage(self):
        f = np.ones((9, 8)) * 0.1
        data = (f, np.ones((9, 6)) * 0.2, np.full(9, 1 / 9), np.full((9, 4), 0.25))
        a, b = (
            r.cell(data, np.zeros((9, 4)), np.full(76, 0.1), key)
            for key in ("memory", "late")
        )
        np.testing.assert_array_equal(a[0], b[0])
        self.assertGreater(float(abs(a[1] - b[1]).max()), 0.01)
