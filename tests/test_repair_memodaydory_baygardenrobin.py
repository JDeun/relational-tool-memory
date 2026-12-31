import unittest

import rtm_repair_memodaydory_baygardenrobin as own
import rtm_repair_memodaydory_cobaltpondlark as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 339166001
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
        self.assertEqual(z["scores"]["paired_cut"][:3], z["scores"]["newcalc"][:3])
        self.assertTrue(all(0 < t < 1 for t in z["gain"]))
        errors = r.model.verify([[z]], models, own.PATHS, own.forward)
        self.assertLess(max(errors.values()), 1e-10)
        self.assertEqual(z["scores"]["memory"], z["scores"]["direct"])

    def test_control(self):
        self.assertEqual(next(iter(own.PATHS)), "memory")
        for tag in ("rel", "write", "carry", "cut"):
            self.assertEqual(own.parts(tag), "rel")
        self.assertEqual(own.PATHS["only_write"][0], own.PATHS["memory"][0])
        self.assertEqual(own.PATHS["only_carry"][0], own.PATHS["memory"][0])
