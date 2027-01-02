import unittest

import numpy as np
import rtm_repair_memodaydory_cobaltpondlark as r
import rtm_repair_memodaydory_fernlaketern as own


class Check(unittest.TestCase):
    def test_service(self):
        first = 330766001
        coef = r.model.m.fit(first + 50000, 1)[1]
        models, _curves = r.r.train(first + 60000, coef, 1)
        args = (
            first,
            0,
            r.q.u.KINDS[0],
            False,
            coef,
            r.model.damage(first, 0, r.model.variant(first, 0, 0)),
            models,
        )
        info = own.teach(models, first + 90000, coef, 1)
        self.assertEqual(sum(info["actions"]), info["rows"])
        self.assertGreater(info["rows"], 0)
        z = own.run(*args, allow=lambda t, _: t == 6)
        self.assertEqual(z["audit"]["t"], 6)
        self.assertEqual(z["scores"]["memory"], z["scores"]["direct"])

    def test_control(self):
        X = np.eye(4)
        keep = np.array([True, False, True, False])
        y = np.arange(4, dtype=float)
        np.testing.assert_allclose(own.solve(X, y, keep), [0, 0, 1.6, 0])
        self.assertTrue(np.array_equal(own.design(np.ones((3, 7))), np.zeros((3, 7))))
