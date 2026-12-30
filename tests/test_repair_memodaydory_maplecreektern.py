import itertools
import unittest

import numpy as np
import rtm_repair_memodaydory_maplecreektern as a


class Shared(unittest.TestCase):
    def test_maximum(self):
        for vals in itertools.product((-0.03, 0.0003, 0.0203, 0.043), repeat=4):
            x = np.array(vals).reshape(2, 2)
            y = a.decision(x)
            b = 0.25 * x + 0.75 * x.mean(0) - 0.0003

            def val(i, j, b=b):
                return (
                    (b[0, i - 1] if i else 0)
                    + (b[1, j - 1] if j else 0)
                    - 0.04 * bool(i + j)
                )

            self.assertAlmostEqual(
                val(*y), max(val(i, j) for i in range(3) for j in range(3))
            )

    def test_equality(self):
        x = np.full((2, 2), 0.0203)
        self.assertFalse(a.decision(x).any())
        np.testing.assert_array_equal(a.decision(x + 0.0001), [1, 1])

    def test_synthetic(self):
        s = 214956001
        m = a.train(s)
        t = a.net.core.a.c.fit(s + 50)
        q = a.net.core.sensor.learn(s)
        for k in (0, 5):
            r = a.trial(s + 100 * k, k, t, q, m, 48)
            self.assertEqual(len(r["info"]["routing"]), 12)
            self.assertEqual(r["scores"]["protected"], r["scores"]["fullroute"])
            self.assertEqual(len(r["info"]["unseen"]), 88)
