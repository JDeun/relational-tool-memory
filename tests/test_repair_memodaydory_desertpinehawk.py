import unittest

import numpy as np
import rtm_repair_memodaydory_cobaltpondlark as r
import rtm_repair_memodaydory_desertpinehawk as own


class Check(unittest.TestCase):
    def test_service(self):
        first = 332566001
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
        self.assertGreater(z["detail"]["multiplier"], 0)
        self.assertEqual(
            z["at"]["scores"]["adjust"][:3], z["at"]["scores"]["raw_adjust"][:3]
        )
        self.assertEqual(z["scores"]["memory"], z["scores"]["direct"])

    def test_control(self):
        def obs(v):
            return (0, 0, 0, v), np.array([True]), (v, None, None)

        v = np.array([[0.0, 0.25], [0.5, 0.125]])
        w = np.array([[0.0, 0.0625], [0.25, 0.0625]])
        norm, c = own.normalize(obs(w), obs(v))
        self.assertEqual(c, 0.5)
        np.testing.assert_array_equal(norm[0][3], 2 * w)
        with self.assertRaises(AssertionError):
            own.normalize(obs(w + 0.125), obs(v))
