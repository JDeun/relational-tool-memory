import unittest

import numpy as np
import rtm_repair_memodaydory_frostmereowl as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 306966001
        coef = r.m.fit(first + 50000, 1)[1]
        models, _ = r.train(first + 60000, coef, 1)
        z = r.run(
            first,
            0,
            r.q.u.KINDS[0],
            False,
            coef,
            r.damage(first, 0, r.variant(first, 0, 0)),
            models,
        )
        self.assertEqual(z["scores"]["memory"], z["scores"]["direct"])

    def test_symmetry(self):
        w = np.tile(r.MASS[:, None] * 0.5, (1, 2))
        self.assertAlmostEqual(
            r.gain(w, 0.5, 0.4, [-1, -1], 0), r.gain(w, 0.5, 0.4, [-1, -1], 1)
        )
        w[3, 0] += 0.01
        w[6, 0] -= 0.01
        self.assertGreater(
            abs(r.gain(w, 0.5, 0.4, [-1, -1], 0) - r.gain(w, 0.5, 0.4, [-1, -1], 1)),
            1e-9,
        )
