import unittest

import numpy as np
import rtm_repair_memodaydory_cobaltpondlark as r
import rtm_repair_memodaydory_opalharborrail as own


class Check(unittest.TestCase):
    def test_service(self):
        first = 334766001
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
        z = own.run(*args, allow=lambda t, _: t == 6)
        self.assertEqual(np.shape(z["detail"]["trace"]), (20, 8))
        self.assertEqual(z["scores"]["memory"], z["scores"]["external_trace"])
        self.assertTrue(
            all(
                len(models["tiny_" + k]) == 9
                for k in ("gated", "newcalc", "baseonly", "local")
            )
        )
        errors = r.model.verify([[z]], models, own.PATHS, own.forward)
        self.assertLess(max(errors.values()), 1e-10)
        self.assertEqual(z["scores"]["disable"][:3], z["scores"]["adjust"][:3])
        self.assertEqual(z["scores"]["memory"], z["scores"]["direct"])

    def test_control(self):
        self.assertEqual(own.PATHS["disable"], ("tiny_gated", "stateless", 1.0))
        self.assertEqual(own.PATHS["newcalc"], ("tiny_newcalc", "proxy", 1.0))
        self.assertEqual(own.PATHS["local"], ("tiny_local", "local", 1.0))
        self.assertEqual(own.PATHS["same_local"], ("tiny_gated", "local", 1.0))
