import unittest

import numpy as np
import rtm_repair_memodaydory_frostwoodrobin as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 320566001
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
        self.assertEqual(len(z["strength"]), 20)
        self.assertTrue(all(0 < a < 1 for a in z["strength"]))

    def test_gate(self):
        w = np.ones(81) * 0.05
        h = np.zeros((9, 4))
        f = np.zeros((9, 8))
        p = np.ones(9) / 9
        f[:, 0] = 1.0
        args = ((f, np.ones((9, 6)), p, np.ones((9, 4)) * 0.25), h, w, 0.0)
        key = r.apply_gate(*args, "memory")
        other = r.apply_gate(*args, "contrary")
        np.testing.assert_allclose(key[0], other[0])
        self.assertAlmostEqual(key[-1] + other[-1], 1.0)
        self.assertGreater(abs(key[1] - other[1]).max(), 0.0)
