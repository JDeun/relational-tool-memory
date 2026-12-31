import unittest

import numpy as np
import rtm_repair_memodaydory_cedarcliffauk as r
from rtm_repair_memodaydory_goldsandpipit import damage, variant


class Check(unittest.TestCase):
    def test_service(self):
        first = 318766001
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
        self.assertEqual(z["choices"]["hold"], z["previous"]["memory"])
        i = first + 80000
        y = r.run(
            i, 0, r.q.u.KINDS[0], False, coef, damage(i, 0, variant(i, 0, 0)), models
        )
        self.assertEqual(
            y["window"]["scores"]["old"][3], y["window"]["scores"]["hold"][3]
        )

    def test_order(self):
        features = {"memory": np.ones(2), "nostore": np.zeros(2)}
        u = r.pick({"memory": np.array([-0.4, 0.2])}, features, 0.1)
        self.assertEqual((u["memory"], u["blind"]), (0, 1))
