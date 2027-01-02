import unittest

import numpy as np
import rtm_repair_memodaydory_russetgladewren as r
from rtm_repair_memodaydory_goldsandpipit import damage, variant


class Check(unittest.TestCase):
    def test_service(self):
        first = 318566001
        coef = r.m.fit(first + 50000, 1)[1]
        models, _ = r.train(first + 60000, coef, 1)
        z = r.run(
            first,
            0,
            r.q.u.KINDS[0],
            False,
            coef,
            damage(first, 0, variant(first, 0, 0)),
            models,
        )
        self.assertEqual(z["scores"]["memory"], z["scores"]["direct"])
        self.assertEqual(z["window"]["n"], 8)
        i = first + 80000
        y = r.run(
            i,
            0,
            r.q.u.KINDS[0],
            False,
            coef,
            damage(i, 0, variant(i, 0, 0)),
            models,
        )
        self.assertEqual(y["counts"][0], 7)

    def test_operator(self):
        samples = [({"a": np.array([x, 0.0])}, x) for x in (1.0, -1.0)]
        coef, _ = r.ranker(samples)
        np.testing.assert_allclose(coef["a"], [2 / 2.25, 0])
