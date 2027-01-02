import unittest

import rtm_repair_memodaydory_cobaltpondlark as own
import rtm_repair_memodaydory_cobaltpondlark as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 330166001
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
        z = own.run(*args, allow=lambda t, _: t == 4)
        self.assertEqual(z["audit"]["t"], 4)
        self.assertEqual(len(z["audit"]["choice"]), 6)
        self.assertAlmostEqual(sum(z["audit"]["prior"]), 1)
        quiet = own.run(*args, allow=lambda *args: False)
        self.assertEqual(quiet["scores"]["via_skip"], quiet["scores"]["memory"])
        self.assertEqual(z["scores"]["memory"], z["scores"]["direct"])

    def test_control(self):
        self.assertFalse(r.surprise(1, 0.2))
        self.assertFalse(r.surprise(2, 0.5))
        self.assertTrue(r.surprise(2, 0.49))
        v = r.Verification(None, None, [1, 3])
        with self.assertRaises(AssertionError):
            v.ask("check", 0)
        v.used.add("check")
        with self.assertRaises(AssertionError):
            v.ask("check", 1)
