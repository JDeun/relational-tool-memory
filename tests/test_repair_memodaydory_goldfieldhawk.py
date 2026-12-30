import unittest

import numpy as np
import rtm_repair_memodaydory_goldfieldhawk as f


class Batch(unittest.TestCase):
    def test_distribution(self):
        a = np.array([0.0, 0.2, 0.1, 0.5, 1.0])
        b = np.array([0.0, 0.0, 0.8, 0.5, 0.0])
        p, s = f.outcomes(a, b, np.arange(4.0, 9.0))
        np.testing.assert_allclose(p.sum(1), 1.0, atol=2.0e-12, rtol=0.0)
        np.testing.assert_allclose((p * s).sum(1), 0.0, atol=2.0e-12, rtol=0.0)
        self.assertTrue((p >= 0.0).all())

    def test_value(self):
        S = np.array([[[0.1, 0.6, 0.3], [0.3, 0.4, 0.3]]])
        ab = f.routing.endpoints(S)
        P = np.array([[0.1, 0.445, 0.455], [0.7, 0.1, 0.2]])
        w = np.array([[0.4, 0.2], [0.5, 0.1]])
        mask = np.array([True, False])
        pub = np.array([0, 0])
        old = f.routing.priorities(P, w, mask, pub, ab, S)
        v = f.gain(P, w, mask, pub, ab, S, np.array([0, 0]))
        self.assertTrue((v <= old + 1.0e-12).all())
        self.assertGreater(v[0], 0.0)

    def test_probe(self):
        s = 208756001
        t = f.routing.a.c.fit(s + 50)
        for k in (0, 2, 7):
            out = f.trial(s + 100 * k, k, t, f.routing.fast.sensor.learn(s), 72)
            info = out["info"]
            self.assertEqual(info["destination"][0], 96)
            self.assertEqual(info["routeprotected"][3], 0)
