import unittest

import numpy as np
import rtm_repair_memodaydory_cobaltpondlark as r
import rtm_repair_memodaydory_frosthavenhawk as own


class Check(unittest.TestCase):
    def test_service(self):
        first = 336166001
        coef = r.model.m.fit(first + 50000, 1)[1]
        models, _curves = own.train(first + 60000, coef, 1)
        args = (
            first,
            0,
            r.q.u.KINDS[0],
            False,
            coef,
            r.model.damage(first, 0, r.model.variant(first, 0, 0)),
            models,
        )
        z = own.run(*args, allow=lambda t, _: t == 5)
        self.assertEqual(len(z["detail"]["bounds"]), 20)
        self.assertEqual(len(z["detail"]["bounds"][5]["errors"]), 12)
        errors = r.model.verify([[z]], models, own.PATHS, own.forward)
        self.assertLess(max(errors.values()), 1e-10)
        self.assertEqual(z["scores"]["memory"], z["scores"]["direct"])

    def test_control(self):
        p = np.array([0.5, 0.5, 0.0])
        c = np.array(
            [[0.32, 0.59, 0.06, 0.03], [0.32, 0.06, 0.59, 0.03], [1.0, 0.0, 0.0, 0.0]]
        )
        self.assertEqual(own.certify(p, c, 0, None, True)[0], -1)
        self.assertEqual(own.certify(p, c, 1, None, True)[0], 1)
        self.assertEqual(own.certify(p, c, 1, 0.0, True)[0], 0)
        c = 2.0 + np.sin(np.arange(36).reshape(9, 4))
        c /= c.sum(1, keepdims=True)
        p = np.arange(1, 10) / 45.0
        for span in (0.0, 3.2, None):
            for j in range(4):
                self.assertLess(own.certify(p, c, j, span, True)[1], 1e-10)
