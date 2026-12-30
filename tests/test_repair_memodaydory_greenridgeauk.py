import unittest

import numpy as np
import rtm_repair_memodaydory_greenridgeauk as c


class Certify(unittest.TestCase):
    def test_either(self):
        x = np.zeros(10)
        y = x.copy()
        y[[0, 3, 7]] = 1
        np.testing.assert_array_equal(
            c.difference(x, y, [3, 2, 0, 1, 4]), [1, 0, 1, 1, 0]
        )

    def test_type(self):
        u = np.array([0.8, 0.25])
        v = c.value(u, np.full(2, 0.5), u - 0.1, u + 0.1)
        np.testing.assert_allclose(v, 0, atol=1.0e-12)

    def test_choice(self):
        s = 216356001
        z = c.router.train(s)
        r = c.trial(s + 400, 4, c.core.a.c.fit(s + 50), c.core.sensor.learn(s), z, 96)
        v = r["info"]["offer"]
        self.assertEqual(v[0] - v[6], v[15])
        self.assertEqual(v[0] - v[7], v[13])
        self.assertEqual(r["scores"]["protected"], r["scores"]["lockedfree"])
        self.assertEqual(len(r["info"]["unseen"]), 92)
