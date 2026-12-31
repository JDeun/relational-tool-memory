import unittest

import rtm_repair_memodaydory_cloudwoodpiper as own
import rtm_repair_memodaydory_cobaltpondlark as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 332166001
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
        z = own.run(*args, allow=lambda t, _: t == 5)
        self.assertEqual(z["pivot"], 5)
        self.assertEqual(
            [z[k]["n"] for k in ("before", "at", "next4", "later", "after")],
            [5, 1, 4, 14, 15],
        )
        self.assertEqual(z["at"]["scores"]["erase_after"][4], 0)
        quiet = own.run(*args, allow=lambda *_: False)
        self.assertIsNone(quiet["at"])
        self.assertEqual(quiet["before"]["scores"]["skip_memory"][4], 0)
        self.assertEqual(z["scores"]["memory"], z["scores"]["direct"])

    def test_control(self):
        self.assertEqual(own.PATHS["neither"], ("gated", "stateless", 0.0))
        self.assertEqual(own.PATHS["disable"], ("gated", "stateless", 1.0))
        self.assertEqual(own.PATHS["nofeed"], ("gated", "scalar", 0.0))
