import unittest

import rtm_repair_memodaydory_cobaltpondlark as r
import rtm_repair_memodaydory_saltbirchjay as own


class Check(unittest.TestCase):
    def test_service(self):
        first = 332966001
        coef = r.model.m.fit(first + 50000, 1)[1]
        models, curves = own.train(first + 60000, coef, 1)
        args = (
            first,
            0,
            r.q.u.KINDS[0],
            False,
            coef,
            r.model.damage(first, 0, r.model.variant(first, 0, 0)),
            models,
        )
        z = own.run(*args, allow=lambda t, _: t == 4)
        self.assertEqual(len(z["detail"]["cert"]), 20)
        self.assertEqual(set(curves["sensitive"]), {"gated", "newcalc", "baseonly"})
        errors = r.model.verify([[z]], models, own.PATHS, own.forward)
        self.assertLess(max(errors.values()), 1e-10)
        self.assertEqual(z["scores"]["memory"], z["scores"]["direct"])

    def test_control(self):
        self.assertEqual(own.PATHS["memory"], ("wide_gated", "scalar", 1.0))
        self.assertEqual(own.PATHS["disable"], ("wide_gated", "stateless", 1.0))
        self.assertEqual(own.PATHS["newcalc"], ("wide_newcalc", "proxy", 1.0))
