import unittest

import numpy as np
import rtm_repair_memodaydory_cobaltpondlark as r
import rtm_repair_memodaydory_goldencovekite as own


class Check(unittest.TestCase):
    def test_service(self):
        first = 338966001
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
        self.assertEqual(z["scores"]["lag"][:3], z["scores"]["fixed"][:3])
        self.assertLess(max(v[2] for v in z["detail"]["stats"][:3]), 1e-10)
        errors = r.model.verify([[z]], models, own.PATHS, own.forward)
        self.assertLess(max(errors.values()), 1e-10)
        self.assertEqual(z["scores"]["memory"], z["scores"]["direct"])

    def test_control(self):
        self.assertEqual(next(iter(own.PATHS)), "memory")
        rates = own.fixed_rates(None, "early", None, None, None)
        self.assertEqual(rates, (1.0, 0.0))
        self.assertEqual(own.fixed_rates(None, "late", None, None, None), (1.0, 1.0))
        self.assertAlmostEqual(own.conditional(np.zeros((2, 2, 10)))[0, 0].sum(), 1.0)
