import unittest

import numpy as np
import rtm_repair_memodaydory_silverbanklark as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 316966001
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
        self.assertEqual(np.shape(z["risks"]), (3, 2))
        self.assertEqual(z["active"]["n"], 3)

    def test_antisymmetric(self):
        f = {"memory": np.ones(14)}
        w = {"memory": np.arange(14.0)}
        self.assertEqual(r.policy(f, w, (0, 1))[0]["memory"], 1)
        self.assertEqual(r.policy(f, w, (1, 0))[0]["memory"], 0)
