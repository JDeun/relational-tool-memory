import unittest

import numpy as np
import rtm_repair_memodaydory_cobaltpondlark as r
import rtm_repair_memodaydory_frostcovekite as own


class Check(unittest.TestCase):
    def test_service(self):
        first = 334166001
        coef = r.model.m.fit(first + 50000, 1)[1]
        models, _curves = own.e.train(first + 60000, coef, 1)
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
        for key in ("memory", "original"):
            info = z["detail"][key]
            self.assertEqual(len(info["envelope"]), 2)
            self.assertEqual(np.shape(info["decomposition"]), (4, 6))
            self.assertTrue(all(c[2] < 1e-10 for c in info["envelope"]))
        errors = r.model.verify([[z]], models, own.PATHS, own.e.forward)
        self.assertLess(max(errors.values()), 1e-10)
        self.assertEqual(z["scores"]["memory"], z["scores"]["direct"])

    def test_control(self):
        self.assertEqual(len(own.CHOICE), 512)
        values = [8, 3, 5, 2]
        keys = ["a", "a_swap_h", "a_swap_p", "a_once"]
        fake = {
            "scores": {k: [n] * 3 for k, n in zip(keys, values, strict=True)},
            "diag": {"brier_" + k: n for k, n in zip(keys, values, strict=True)},
        }
        self.assertEqual(own.effects(fake, "a")[0], [6, 1, 3, 2, 4, 8])
        self.assertEqual(own.effects(fake, "a")[-1], [-6, -1, -3, -2, -4, -8])
