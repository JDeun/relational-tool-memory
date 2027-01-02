import unittest

import numpy as np
import rtm_repair_memodaydory_juniperhilljay as a


class Portfolio(unittest.TestCase):
    def test_fit(self):
        s = 216956001
        m = a.train(s)
        self.assertEqual(m[6].shape, (8, 2))
        q = a.trial(s, 0, a.core.a.c.fit(s + 50), a.core.sensor.learn(s), m, 48)
        self.assertEqual(len(q["info"]["decision"]), 14)
        self.assertEqual(q["scores"]["protected"], q["scores"]["fullroute"])
        self.assertEqual(len(q["info"]["unseen"]), 92)

    def test_routes(self):
        model = [None] * 4 + [
            np.ones((8, 2)),
            np.ones(2),
            np.eye(8, 2),
            None,
            np.zeros((8, 2)),
        ]
        for i, want in enumerate((3, 1, 0)):
            H = np.zeros((12, 8))
            H[:, i] = 1
            np.testing.assert_array_equal(a.select(model, H, "row"), np.full(12, want))
            self.assertFalse(a.select(model, H, "held").any())
