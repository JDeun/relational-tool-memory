import unittest

import numpy as np
import rtm_repair_memodaydory_ochrevalleyowl as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 310966001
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
        self.assertGreater(z["level"], 0.0)

    def test_reverse(self):
        from rtm_repair_memodaydory_eveningcoastlark import keep

        a = np.arange(7) * 0.1
        p = r.MASS
        self.assertAlmostEqual(
            keep("memory", a, p, p, 0.2) + keep("memory", -a, p, p, 0.2), 1.0
        )
