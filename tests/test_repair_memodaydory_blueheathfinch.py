import unittest

import numpy as np
import rtm_repair_memodaydory_blueheathfinch as r


class Modes(unittest.TestCase):
    def test_inversion(self):
        p = np.arange(40).reshape(2, 10, 2) / 780
        v = r.moments(p)
        np.testing.assert_allclose(p, r.invert(v), atol=1e-14)
        for n in (30, 31, 40):
            z = r.expand(r.compress(v, n))
            self.assertGreaterEqual(r.invert(z).min(), -1e-14)
            np.testing.assert_equal(z[:3], v[:3])

    def test_cert(self):
        seed = 300766001
        coef = r.m.fit(seed + 50000, 1)[1]
        models, _ = r.train(seed + 60000, coef, 1)
        v = r.run(
            seed,
            3,
            "return",
            True,
            coef,
            r.damage(seed, 3, 3),
            models,
            r.fold(models["memory"]),
        )
        self.assertEqual(v["scores"]["memory"], v["scores"]["direct"])
        self.assertEqual(v["checks"][0], 19)
